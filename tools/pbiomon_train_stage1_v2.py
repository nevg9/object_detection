#!/usr/bin/env python3
"""Stage-1 2-class (0: animal, 1: person + empty negative) YOLO11l trainer, 3-domain evaluator,
and hard-crop miner for Cascade v2.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import pbiomon_augment
from pbiomon_crop_utils import (
    box_iou_matrix,
    is_night_ir_bgr,
    label_path_for_image,
    read_jsonl_gz,
    write_jsonl_gz,
    yolo_label_to_xyxy,
)
from pbiomon_human_autolabel import BUCKET_A


IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)


def _load_image_list(list_path: Path, max_images: int = 0) -> list[Path]:
    base = list_path.parent
    paths: list[Path] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        p = Path(s)
        paths.append(p if p.is_absolute() else (base / p))
    if max_images > 0:
        paths = paths[:max_images]
    return paths


def _match_ap_per_class(
    pred_records: list[dict[str, Any]],
    target_cls: int,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS,
) -> dict[str, float]:
    """Compute exact Ultralytics-style AP50, AP50:95, and recall@conf for a single class."""
    all_tp: list[np.ndarray] = []
    all_conf: list[float] = []
    total_gt = 0

    for rec in pred_records:
        gt_boxes = np.array([g["xyxy"] for g in rec["gts"] if int(g["cls"]) == target_cls], dtype=np.float32)
        preds = [p for p in rec["preds"] if int(p["cls"]) == target_cls]
        preds.sort(key=lambda x: x["conf"], reverse=True)
        total_gt += len(gt_boxes)
        if not preds:
            continue

        pred_boxes = np.array([p["xyxy"] for p in preds], dtype=np.float32)
        pred_confs = [float(p["conf"]) for p in preds]
        tp = np.zeros((len(preds), len(iou_thresholds)), dtype=bool)
        if len(gt_boxes) > 0:
            ious = box_iou_matrix(gt_boxes, pred_boxes)
            for t_idx, thr in enumerate(iou_thresholds):
                matches = np.nonzero(ious >= float(thr))
                if len(matches[0]) == 0:
                    continue
                pairs = np.stack([matches[0], matches[1], ious[matches]], axis=1)
                if len(pairs) > 1:
                    pairs = pairs[pairs[:, 2].argsort()[::-1]]
                    _, up = np.unique(pairs[:, 1], return_index=True)
                    pairs = pairs[up]
                    _, ug = np.unique(pairs[:, 0], return_index=True)
                    pairs = pairs[ug]
                tp[pairs[:, 1].astype(np.int64), t_idx] = True
        all_tp.append(tp)
        all_conf.extend(pred_confs)

    if total_gt == 0 or not all_tp:
        return {"gt_boxes": total_gt, "ap50": 0.0, "ap50_95": 0.0, "recall_at_005": 0.0, "recall_at_020": 0.0}

    tp_cat = np.concatenate(all_tp, axis=0)
    conf_arr = np.asarray(all_conf, dtype=np.float32)
    order = np.argsort(-conf_arr)
    tp_cat = tp_cat[order]
    conf_arr = conf_arr[order]

    tpc = tp_cat.cumsum(axis=0)
    fpc = (~tp_cat).cumsum(axis=0)
    recall = tpc / max(total_gt, 1)
    precision = tpc / np.maximum(tpc + fpc, 1e-12)

    aps = np.zeros(len(iou_thresholds), dtype=np.float64)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for t_idx in range(len(iou_thresholds)):
        mrec = np.concatenate(([0.0], recall[:, t_idx], [1.0]))
        mpre = np.concatenate(([1.0], precision[:, t_idx], [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101)
        aps[t_idx] = float(integrate(np.interp(x, mrec, mpre), x))

    m005 = conf_arr >= 0.05
    m020 = conf_arr >= 0.20
    rec005 = float(tp_cat[m005, 0].sum() / total_gt) if m005.any() else 0.0
    rec020 = float(tp_cat[m020, 0].sum() / total_gt) if m020.any() else 0.0
    return {
        "gt_boxes": int(total_gt),
        "ap50": round(float(aps[0]), 5),
        "ap50_95": round(float(aps.mean()), 5),
        "recall_at_005": round(rec005, 5),
        "recall_at_020": round(rec020, 5),
    }


def cmd_train(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    rank = int(os.environ.get("RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    external_ddp = world_size > 1 and rank >= 0

    camera_trap_aug = bool(args.camera_trap_aug)
    watermark_mask = bool(args.watermark_mask)
    watermark_prob = float(args.watermark_mask_prob)
    watermark_margin = float(args.watermark_margin)

    class Stage1V2Trainer(DetectionTrainer):
        def __init__(self, *t_args, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            if external_ddp:
                self.world_size = world_size

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode=mode, batch=batch)
            if mode == "train" and (camera_trap_aug or watermark_mask):
                pbiomon_augment.install_camera_trap_transforms(
                    ds,
                    camera_trap_aug=camera_trap_aug,
                    watermark_mask=watermark_mask,
                    watermark_mask_prob=watermark_prob,
                    watermark_margin=watermark_margin,
                    close_degrade_on_close_mosaic=True,
                )
            return ds

        def _setup_ddp(self):
            if external_ddp:
                torch.cuda.set_device(local_rank)
                self.device = torch.device("cuda", local_rank)
                os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
                torch.distributed.init_process_group(
                    backend="nccl",
                    timeout=dt.timedelta(minutes=60),
                    rank=rank,
                    world_size=world_size,
                )
            else:
                super()._setup_ddp()

        def final_eval(self):
            if external_ddp:
                pass
            else:
                super().final_eval()

    if float(args.warmup_bias_lr) > float(args.lr0):
        raise ValueError(
            f"AdamW warmup_bias_lr ({args.warmup_bias_lr}) must not exceed lr0 ({args.lr0}); "
            "Ultralytics default 0.1 causes BN/cls bias explosion under AdamW."
        )

    model = YOLO(str(args.weights), task="detect")
    train_kwargs: dict[str, Any] = dict(
        data=str(args.data),
        project=str(args.project),
        name=str(args.name),
        exist_ok=True,
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        nbs=int(args.nbs),
        workers=int(args.workers),
        device=local_rank if external_ddp else args.device,
        optimizer="AdamW",
        lr0=float(args.lr0),
        lrf=float(args.lrf),
        cos_lr=True,
        weight_decay=float(args.weight_decay),
        warmup_epochs=float(args.warmup_epochs),
        warmup_bias_lr=float(args.warmup_bias_lr),
        box=float(args.box_gain),
        dfl=float(args.dfl_gain),
        cls=float(args.cls_gain),
        mosaic=float(args.mosaic),
        close_mosaic=int(args.close_mosaic),
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
        flipud=0.0,
        degrees=5.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        patience=int(args.patience),
        amp=True,
        seed=int(args.seed),
        deterministic=False,
        plots=False,
        save=True,
        save_period=int(args.save_period),
        val=True,
        resume=bool(args.resume),
        trainer=Stage1V2Trainer,
    )
    model.train(**train_kwargs)

    if external_ddp and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def _predict_list_sharded(
    model: Any,
    img_paths: list[Path],
    *,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    batch_size: int,
    device: str,
    rank: int,
    world_size: int,
    read_gts: bool = True,
    tag: str = "eval",
    include_ir: bool = False,
) -> list[dict[str, Any]]:
    import cv2
    from PIL import ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    shard = img_paths[rank::world_size]
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for start in range(0, len(shard), batch_size):
        chunk = shard[start : start + batch_size]
        valid_paths: list[Path] = []
        valid_bgrs: list[np.ndarray] = []
        for p in chunk:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                continue
            valid_paths.append(p)
            valid_bgrs.append(bgr)
        if not valid_paths:
            continue
        results = model.predict(
            source=valid_bgrs,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            half=torch.cuda.is_available(),
            device=device,
            verbose=False,
        )
        for img_path, bgr, res in zip(valid_paths, valid_bgrs, results):
            oh, ow = int(res.orig_shape[0]), int(res.orig_shape[1])
            preds = []
            if res.boxes is not None and len(res.boxes) > 0:
                for box, score, cid in zip(
                    res.boxes.xyxy.detach().cpu().numpy(),
                    res.boxes.conf.detach().cpu().numpy(),
                    res.boxes.cls.detach().cpu().numpy().astype(int),
                ):
                    preds.append({
                        "xyxy": [round(float(v), 2) for v in box.tolist()],
                        "conf": round(float(score), 5),
                        "cls": int(cid),
                    })
            gts = []
            if read_gts:
                lbl_path = label_path_for_image(img_path)
                if lbl_path.is_file():
                    for line in lbl_path.read_text(encoding="utf-8").splitlines():
                        parsed = yolo_label_to_xyxy(line, ow, oh)
                        if parsed is not None:
                            gcid, gbox = parsed
                            gts.append({
                                "xyxy": [round(float(v), 2) for v in gbox],
                                "cls": int(gcid),
                            })
            rows.append({
                "image": str(img_path),
                "w": ow,
                "h": oh,
                "preds": preds,
                "gts": gts,
                **({"is_ir": bool(is_night_ir_bgr(bgr))} if include_ir else {}),
            })
        if rank == 0 and ((start // batch_size) % 25 == 0 or start + batch_size >= len(shard)):
            done = min(start + batch_size, len(shard))
            rate = done / max(time.time() - t0, 1e-3)
            print(f"[{tag} rank=0] {done}/{len(shard)} imgs ({rate:.1f} img/s/gpu)", flush=True)
    return rows


def _gather_rows(rows: list[dict[str, Any]], tmp_prefix: Path, rank: int, world_size: int) -> list[dict[str, Any]]:
    if world_size == 1:
        return rows
    sp = tmp_prefix.with_name(f"{tmp_prefix.name}.rank{rank}.jsonl.gz")
    write_jsonl_gz(sp, rows)
    torch.distributed.barrier()
    merged: list[dict[str, Any]] = []
    if rank == 0:
        for r in range(world_size):
            rp = tmp_prefix.with_name(f"{tmp_prefix.name}.rank{r}.jsonl.gz")
            merged.extend(read_jsonl_gz(rp))
            rp.unlink(missing_ok=True)
    torch.distributed.barrier()
    return merged


def cmd_eval_3domain(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

    out_path = Path(args.out)
    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        torch.distributed.barrier()

    model = YOLO(str(args.weights), task="detect")
    ds_dir = Path(args.stage1_dataset_dir)

    archive_imgs = _load_image_list(ds_dir / "val_archive_2cls.txt")
    empty_imgs = _load_image_list(ds_dir / "val_empty.txt")
    human_all_imgs = _load_image_list(ds_dir / "val_human_all.txt")
    human_lbl_imgs = _load_image_list(ds_dir / "val_human_labeled.txt")

    arch_rows = _gather_rows(
        _predict_list_sharded(
            model, archive_imgs, imgsz=args.imgsz, conf=0.01, iou=0.65, max_det=60,
            batch_size=args.batch_size, device=device, rank=rank, world_size=world_size,
            read_gts=True, tag="eval-archive",
        ),
        out_path.parent / "_tmp_arch", rank, world_size,
    )
    emp_rows = _gather_rows(
        _predict_list_sharded(
            model, empty_imgs, imgsz=args.imgsz, conf=0.05, iou=0.65, max_det=40,
            batch_size=args.batch_size, device=device, rank=rank, world_size=world_size,
            read_gts=False, tag="eval-empty",
        ),
        out_path.parent / "_tmp_emp", rank, world_size,
    )
    hum_all_rows = _gather_rows(
        _predict_list_sharded(
            model, human_all_imgs, imgsz=args.imgsz, conf=0.01, iou=0.65, max_det=40,
            batch_size=args.batch_size, device=device, rank=rank, world_size=world_size,
            read_gts=False, tag="eval-human-all",
        ),
        out_path.parent / "_tmp_hum_all", rank, world_size,
    )
    hum_lbl_rows = _gather_rows(
        _predict_list_sharded(
            model, human_lbl_imgs, imgsz=args.imgsz, conf=0.01, iou=0.65, max_det=40,
            batch_size=args.batch_size, device=device, rank=rank, world_size=world_size,
            read_gts=True, tag="eval-human-lbl",
        ),
        out_path.parent / "_tmp_hum_lbl", rank, world_size,
    )

    if rank == 0:
        animal_metrics = _match_ap_per_class(arch_rows, target_cls=0)
        # How often does Stage-1 fire a false person box on archive animal images?
        false_person_on_animal = {
            f"conf_{thr:.2f}": round(
                100.0 * sum(any(p["cls"] == 1 and p["conf"] >= thr for p in r["preds"]) for r in arch_rows)
                / max(len(arch_rows), 1),
                3,
            )
            for thr in (0.20, 0.35, 0.50)
        }

        empty_sweep = {}
        for thr in (0.15, 0.20, 0.25, 0.30, 0.40):
            clean = sum(1 for r in emp_rows if not any(p["conf"] >= thr for p in r["preds"]))
            fp_boxes = sum(sum(1 for p in r["preds"] if p["conf"] >= thr) for r in emp_rows)
            empty_sweep[f"conf_{thr:.2f}"] = {
                "empty_acc": round(clean / max(len(emp_rows), 1), 5),
                "fpr_pct": round(100.0 * (1.0 - clean / max(len(emp_rows), 1)), 3),
                "avg_fp_boxes": round(fp_boxes / max(len(emp_rows), 1), 4),
            }

        human_img_recall = {}
        for thr in (0.15, 0.20, 0.30, 0.45):
            has_p = sum(1 for r in hum_all_rows if any(p["cls"] == 1 and p["conf"] >= thr for p in r["preds"]))
            has_any = sum(1 for r in hum_all_rows if any(p["conf"] >= thr for p in r["preds"]))
            human_img_recall[f"conf_{thr:.2f}"] = {
                "person_img_recall": round(has_p / max(len(hum_all_rows), 1), 5),
                "any_box_img_recall": round(has_any / max(len(hum_all_rows), 1), 5),
            }

        person_box_metrics = _match_ap_per_class(hum_lbl_rows, target_cls=1)
        empty_acc_025 = empty_sweep["conf_0.25"]["empty_acc"]
        score_s1 = 0.45 * animal_metrics["ap50"] + 0.35 * person_box_metrics["ap50"] + 0.20 * empty_acc_025

        report = {
            "weights": str(args.weights),
            "imgsz": int(args.imgsz),
            "score_s1": round(score_s1, 5),
            "animal_archive_20245": {
                **animal_metrics,
                "images": len(arch_rows),
                "false_person_img_pct": false_person_on_animal,
            },
            "empty_domain": {
                "images": len(emp_rows),
                "sweep": empty_sweep,
            },
            "human_domain": {
                "all_images": len(hum_all_rows),
                "image_level_recall": human_img_recall,
                "labeled_images": len(hum_lbl_rows),
                "person_box_metrics": person_box_metrics,
            },
        }
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

        if args.save_archive_proposals:
            prop_rows = [
                {
                    "image": r["image"],
                    "w": r["w"],
                    "h": r["h"],
                    "proposals": r["preds"],
                }
                for r in arch_rows
            ]
            write_jsonl_gz(Path(args.save_archive_proposals), prop_rows)

    if world_size > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def cmd_mine_stage2_crops(args: argparse.Namespace) -> None:
    """Mine hard BG false-positive boxes (from frozen/train + no_target/train) and person crops."""
    from ultralytics import YOLO

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        torch.distributed.barrier()

    model = YOLO(str(args.weights), task="detect")

    # 1. Mine hard BG boxes from a stratified subsample of frozen/train + no_target/train
    ds_dir = Path(args.stage1_dataset_dir)
    rng = np.random.default_rng(42)

    all_train = _load_image_list(ds_dir / "train.txt")
    # Prioritize 100% pure empty images first (no_target + frozen empty), then sample animal images.
    # On animal images, cap mined BG box conf at <= bg_animal_max_conf (default 0.65) so an unlabelled
    # second real animal in the background is never mis-taught as `bg`.
    seen: set[str] = set()
    empty_bg_imgs: list[Path] = []
    animal_bg_imgs: list[Path] = []
    for p in all_train:
        s = str(p)
        if s in seen or "human_action" in s:
            continue
        seen.add(s)
        if "no_target" in s:
            empty_bg_imgs.append(p)
        else:
            animal_bg_imgs.append(p)

    # Scan all available no_target empty images (up to max_bg_scan_images), fill remaining budget with animal images
    mine_bg_imgs: list[Path] = []
    if args.max_bg_scan_images > 0:
        if len(empty_bg_imgs) > args.max_bg_scan_images:
            idx = rng.choice(len(empty_bg_imgs), size=int(args.max_bg_scan_images), replace=False)
            mine_bg_imgs.extend(empty_bg_imgs[int(i)] for i in sorted(idx))
        else:
            mine_bg_imgs.extend(empty_bg_imgs)
            rem = int(args.max_bg_scan_images) - len(mine_bg_imgs)
            if rem > 0 and animal_bg_imgs:
                if len(animal_bg_imgs) > rem:
                    idx = rng.choice(len(animal_bg_imgs), size=rem, replace=False)
                    mine_bg_imgs.extend(animal_bg_imgs[int(i)] for i in sorted(idx))
                else:
                    mine_bg_imgs.extend(animal_bg_imgs)
    else:
        mine_bg_imgs = empty_bg_imgs + animal_bg_imgs

    bg_pred_rows = _predict_list_sharded(
        model, mine_bg_imgs, imgsz=args.imgsz, conf=float(args.bg_conf), iou=0.65, max_det=20,
        batch_size=args.batch_size, device=device, rank=rank, world_size=world_size,
        read_gts=True, tag="mine-bg",
    )
    local_bg: list[dict[str, Any]] = []
    for r in bg_pred_rows:
        if not r["preds"]:
            continue
        has_gt = len(r["gts"]) > 0
        p_arr = np.array([p["xyxy"] for p in r["preds"]], dtype=np.float32)
        if has_gt:
            g_arr = np.array([g["xyxy"] for g in r["gts"]], dtype=np.float32)
            max_ious = box_iou_matrix(p_arr, g_arr).max(axis=1)
        else:
            max_ious = np.zeros(len(p_arr), dtype=np.float32)
        hard_negs = [
            {**p, "from_empty": (not has_gt)}
            for p, iou_v in zip(r["preds"], max_ious)
            if float(iou_v) < float(args.bg_max_iou)
            and ((not has_gt) or float(p["conf"]) <= float(args.bg_animal_max_conf))
        ]
        if hard_negs:
            real_img = str(Path(r["image"]).resolve())
            local_bg.append({
                "image": real_img,
                "w": r["w"],
                "h": r["h"],
                "hard_negatives": hard_negs,
            })

    merged_bg = _gather_rows(local_bg, out_dir / "_tmp_mine_bg", rank, world_size)

    # 2. Build person crops from Bucket A auto-labeled human_action/train
    if rank == 0:
        # Sort: prioritize pure-empty FPs first (sorted by conf desc), then animal-image FPs
        flat_bg = []
        for row in merged_bg:
            for hn in row["hard_negatives"]:
                flat_bg.append((1 if hn.get("from_empty") else 0, float(hn["conf"]), row["image"], row["w"], row["h"], hn))
        flat_bg.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if args.max_bg_boxes > 0:
            flat_bg = flat_bg[: int(args.max_bg_boxes)]
        grouped: dict[str, dict[str, Any]] = {}
        n_from_empty = 0
        for is_emp, _, img, w, h, hn in flat_bg:
            n_from_empty += is_emp
            entry = grouped.setdefault(img, {"image": img, "w": w, "h": h, "hard_negatives": []})
            entry["hard_negatives"].append(hn)
        bg_out = out_dir / "stage2_hard_bg.jsonl.gz"
        write_jsonl_gz(bg_out, list(grouped.values()))

        person_rows: list[dict[str, Any]] = []
        if args.human_autolabel_records:
            recs = read_jsonl_gz(Path(args.human_autolabel_records))
            for rec in recs:
                if rec["bucket"] != BUCKET_A:
                    continue
                if not rec["person_boxes"]:
                    continue
                person_rows.append({
                    "image": str(Path(rec["image"]).resolve()),
                    "w": int(rec["w"]),
                    "h": int(rec["h"]),
                    "person_boxes": rec["person_boxes"],
                })
        person_out = out_dir / "stage2_person_crops.jsonl.gz"
        write_jsonl_gz(person_out, person_rows)

        summary = {
            "bg_images": len(grouped),
            "bg_boxes": len(flat_bg),
            "bg_boxes_from_empty": int(n_from_empty),
            "bg_boxes_from_animal_img": int(len(flat_bg) - n_from_empty),
            "bg_out": str(bg_out),
            "person_images": len(person_rows),
            "person_boxes": sum(len(r["person_boxes"]) for r in person_rows),
            "person_out": str(person_out),
        }
        (out_dir / "mine_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)

    if world_size > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 v2 (animal/person + empty) trainer, evaluator, and crop miner.")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--weights", required=True)
    tr.add_argument("--project", required=True)
    tr.add_argument("--name", default="stage1_yolo11l_800")
    tr.add_argument("--epochs", type=int, default=40)
    tr.add_argument("--imgsz", type=int, default=800)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--nbs", type=int, default=128)
    tr.add_argument("--workers", type=int, default=2)
    tr.add_argument("--device", default="0")
    tr.add_argument("--lr0", type=float, default=4e-4)
    tr.add_argument("--lrf", type=float, default=0.01)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--warmup-epochs", type=float, default=3.0)
    tr.add_argument("--warmup-bias-lr", type=float, default=0.0)
    tr.add_argument("--box-gain", type=float, default=7.5)
    tr.add_argument("--dfl-gain", type=float, default=1.5)
    tr.add_argument("--cls-gain", type=float, default=0.7)
    tr.add_argument("--mosaic", type=float, default=1.0)
    tr.add_argument("--close-mosaic", type=int, default=8)
    tr.add_argument("--patience", type=int, default=15)
    tr.add_argument("--save-period", type=int, default=5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--camera-trap-aug", action="store_true", default=True)
    tr.add_argument("--no-camera-trap-aug", dest="camera_trap_aug", action="store_false")
    tr.add_argument("--watermark-mask", action="store_true", default=True)
    tr.add_argument("--no-watermark-mask", dest="watermark_mask", action="store_false")
    tr.add_argument("--watermark-mask-prob", type=float, default=0.35)
    tr.add_argument("--watermark-margin", type=float, default=0.08)
    tr.add_argument("--resume", action="store_true")

    ev = sub.add_parser("eval-3domain")
    ev.add_argument("--weights", required=True)
    ev.add_argument("--stage1-dataset-dir", required=True)
    ev.add_argument("--imgsz", type=int, default=800)
    ev.add_argument("--batch-size", type=int, default=24)
    ev.add_argument("--out", required=True)
    ev.add_argument("--save-archive-proposals", default="")

    mn = sub.add_parser("mine-stage2-crops")
    mn.add_argument("--weights", required=True)
    mn.add_argument("--stage1-dataset-dir", required=True)
    mn.add_argument("--human-autolabel-records", default="")
    mn.add_argument("--imgsz", type=int, default=800)
    mn.add_argument("--batch-size", type=int, default=24)
    mn.add_argument("--bg-conf", type=float, default=0.05)
    mn.add_argument("--bg-max-iou", type=float, default=0.15)
    mn.add_argument("--bg-animal-max-conf", type=float, default=0.65)
    mn.add_argument("--max-bg-scan-images", type=int, default=150000)
    mn.add_argument("--max-bg-boxes", type=int, default=80000)
    mn.add_argument("--out-dir", required=True)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval-3domain":
        cmd_eval_3domain(args)
    elif args.cmd == "mine-stage2-crops":
        cmd_mine_stage2_crops(args)


if __name__ == "__main__":
    main()
