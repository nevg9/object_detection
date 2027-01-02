#!/usr/bin/env python3
"""End-to-end 3-domain (Empty / Human / Animal) joint evaluation for Pbiomon Cascade v2.

The animal cache contains only Stage-1 animal boxes. Its person count covers
animal-to-person rerouting only. Report ranking AP independently from the
thresholded image and box metrics. IR is a grayscale heuristic.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from pbiomon_attr_head import build_attribute_schema
from pbiomon_cascade_eval import (
    _ProposalCropDataset,
    evaluate_cascade_records,
    match_predictions_to_gt,
)
from pbiomon_crop_utils import read_jsonl_gz, write_jsonl_gz
from pbiomon_stage2_model import Stage2CascadeClassifier, build_stage2_from_registry
from pbiomon_train import checksum
from pbiomon_train_stage1_v2 import (
    _gather_rows,
    _load_image_list,
    _match_ap_per_class,
    _predict_list_sharded,
)


def attach_archive_origins(frozen: Path, archive_rows):
    origins = {}
    with gzip.open(frozen / "manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "test" and row["origin"] in ("archive_photo", "archive_video"):
                key = frozen / row["image"]
                if key in origins:
                    raise ValueError(f"Duplicate Archive frame: {key}")
                origins[key] = row["origin"]
    if set(origins) != {Path(r["image"]) for r in archive_rows} or len(origins) != len(archive_rows):
        raise ValueError("Archive proposal images differ from held-out manifest entries")
    for row in archive_rows:
        row["origin"] = origins[Path(row["image"])]


def save_archive_cache(path, args, rows, predictions, features):
    """Persist one ordered, evaluation-only row per crop, without labels or pixels."""
    keys = [(i, j) for i, row in enumerate(rows) for j in range(len(row["proposals"]))]
    if list(predictions) != keys or sum(len(batch) for batch in features) != len(keys):
        raise ValueError("Archive features and scores do not match proposal order")
    bg, person, species, gender, age = zip(*predictions.values())
    with path.open("xb") as f:
        np.savez(f, indices=np.asarray(keys, dtype=np.int32), features=np.concatenate(features),
                 bg=np.asarray(bg, dtype=np.float32), person=np.asarray(person, dtype=np.float32),
                 species=np.stack(species), gender=np.stack(gender), age=np.stack(age),
                 proposals_sha256=checksum(args.archive_proposals), checkpoint_sha256=checksum(args.stage2_ckpt),
                 registry_sha256=checksum(args.frozen / "classes.json"))


@torch.no_grad()
def infer_stage2_detailed(
    model: Stage2CascadeClassifier,
    records: list[dict[str, Any]],
    *,
    prop_key: str = "preds",
    out_size: int = 224,
    context_margin: float = 0.12,
    batch_size: int = 128,
    workers: int = 6,
    device: torch.device,
    keep_full_probs: bool = False,
) -> dict[tuple[int, int], tuple[Any, ...]]:
    """Run Stage-2 and return separate (p_bg, p_person[, p_sp, p_g, p_a]) per box."""
    flat_items: list[tuple[int, int, str, list[float]]] = []
    for img_idx, rec in enumerate(records):
        img_path = rec["image"]
        for prop_idx, prop in enumerate(rec.get(prop_key) or []):
            flat_items.append((img_idx, prop_idx, img_path, prop["xyxy"]))
    if not flat_items:
        return {}

    ds = _ProposalCropDataset(flat_items, out_size=out_size, context_margin=context_margin)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"))

    model.eval()
    results: dict[tuple[int, int], tuple[Any, ...]] = {}
    use_amp = device.type == "cuda"
    for imgs, metas, img_idxs, prop_idxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        metas = metas.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model.predict_probs(imgs, metas, temp=1.0)
        p_bg = out["p_bg"].cpu().numpy()
        p_person = out["p_person"].cpu().numpy() if "p_person" in out else np.zeros_like(p_bg)
        if keep_full_probs:
            p_sp = out["p_species"].cpu().numpy()
            p_g = out["p_gender"].cpu().numpy()
            p_a = out["p_age"].cpu().numpy()
            for b in range(len(p_bg)):
                results[(int(img_idxs[b]), int(prop_idxs[b]))] = (
                    float(p_bg[b]),
                    float(p_person[b]),
                    p_sp[b],
                    p_g[b],
                    p_a[b],
                )
        else:
            for b in range(len(p_bg)):
                results[(int(img_idxs[b]), int(prop_idxs[b]))] = (float(p_bg[b]), float(p_person[b]))
    return results


def route_box(
    s1_cls: int,
    det_conf: float,
    p_bg: float,
    p_person: float,
    *,
    conf_s1: float,
    person_direct_conf: float,
    theta_bg: float,
    theta_person: float,
    protect_person: bool = False,
) -> tuple[str, float]:
    """Return final routed label ('empty' | 'person' | 'animal') and fused confidence."""
    if det_conf < conf_s1:
        return "empty", 0.0

    # Stage-1 already classified as person
    if s1_cls == 1:
        if protect_person:
            return "person", det_conf
        if det_conf >= person_direct_conf:
            # High-confidence Stage-1 person fast-path; only suppress if Stage-2 is overwhelmingly sure it's empty BG
            if p_bg >= max(theta_bg, 0.85) and p_person < 0.10:
                return "empty", 0.0
            return "person", det_conf
        # Gray-zone Stage-1 person box: let Stage-2 arbitrate
        if p_bg >= theta_bg:
            return "empty", 0.0
        if p_person >= theta_person or p_person >= (1.0 - p_bg - p_person):
            return "person", det_conf
        return "animal", det_conf

    # Stage-1 classified as animal (s1_cls == 0) -> Stage-2 refines
    if p_bg >= theta_bg:
        return "empty", 0.0
    if p_person >= theta_person:
        return "person", float(max(det_conf * p_person, det_conf * 0.5))
    return "animal", det_conf


def evaluate_joint_operating_point(
    empty_rows: list[dict[str, Any]],
    empty_s2: dict[tuple[int, int], tuple[Any, ...]],
    human_rows: list[dict[str, Any]],
    human_s2: dict[tuple[int, int], tuple[Any, ...]],
    human_labeled_set: set[str],
    archive_rows: list[dict[str, Any]],
    archive_s2: dict[tuple[int, int], tuple[Any, ...]],
    *,
    conf_s1: float,
    person_direct_conf: float,
    theta_bg: float,
    theta_person: float,
    protect_person: bool = False,
) -> dict[str, Any]:
    # 1. Empty Domain
    emp_s1_clean = emp_j_clean = 0
    emp_j_fp_animal = emp_j_fp_person = 0
    emp_day_tot = emp_day_j_clean = emp_ir_tot = emp_ir_j_clean = 0
    for i, r in enumerate(empty_rows):
        is_ir = bool(r.get("is_ir"))
        if is_ir:
            emp_ir_tot += 1
        else:
            emp_day_tot += 1
        s1_any = any(p["conf"] >= conf_s1 for p in r["preds"])
        if not s1_any:
            emp_s1_clean += 1
        j_has_a = j_has_p = False
        for j, p in enumerate(r["preds"]):
            p_bg, p_per = empty_s2[(i, j)]
            lbl, _ = route_box(
                p["cls"], p["conf"], p_bg, p_per,
                conf_s1=conf_s1, person_direct_conf=person_direct_conf,
                theta_bg=theta_bg, theta_person=theta_person, protect_person=protect_person,
            )
            if lbl == "animal":
                j_has_a = True
            elif lbl == "person":
                j_has_p = True
        if not j_has_a and not j_has_p:
            emp_j_clean += 1
            if is_ir:
                emp_ir_j_clean += 1
            else:
                emp_day_j_clean += 1
        else:
            if j_has_a:
                emp_j_fp_animal += 1
            if j_has_p:
                emp_j_fp_person += 1

    # 2. Human Domain (image-level recall + Day/IR + labeled box AP50)
    hum_s1_rec = hum_j_rec = hum_j_any = hum_rescued_imgs = hum_animal_imgs = 0
    hum_day_tot = hum_day_s1 = hum_day_j = 0
    hum_ir_tot = hum_ir_s1 = hum_ir_j = 0
    hum_lbl_s1_rows = []
    hum_lbl_j_rows = []
    for i, r in enumerate(human_rows):
        is_ir = bool(r.get("is_ir"))
        if is_ir:
            hum_ir_tot += 1
        else:
            hum_day_tot += 1
        s1_has_p = any(p["cls"] == 1 and p["conf"] >= conf_s1 for p in r["preds"])
        if s1_has_p:
            hum_s1_rec += 1
            if is_ir:
                hum_ir_s1 += 1
            else:
                hum_day_s1 += 1

        j_preds_for_ap = []
        j_has_p = j_has_any = j_has_animal = False
        for j, p in enumerate(r["preds"]):
            p_bg, p_per = human_s2[(i, j)]
            # For box AP keep low-conf boxes too, but use Stage-2 routing for classification/suppression
            lbl_strict, _ = route_box(
                p["cls"], p["conf"], p_bg, p_per,
                conf_s1=conf_s1, person_direct_conf=person_direct_conf,
                theta_bg=theta_bg, theta_person=theta_person, protect_person=protect_person,
            )
            if lbl_strict == "person":
                j_has_p = True
                j_has_any = True
            elif lbl_strict == "animal":
                j_has_any = j_has_animal = True

            lbl_ap, sc_ap = route_box(
                p["cls"], p["conf"], p_bg, p_per,
                conf_s1=0.05, person_direct_conf=person_direct_conf,
                theta_bg=theta_bg, theta_person=theta_person, protect_person=protect_person,
            )
            if lbl_ap == "person":
                j_preds_for_ap.append({"xyxy": p["xyxy"], "conf": sc_ap, "cls": 1})

        if j_has_p:
            hum_j_rec += 1
            if is_ir:
                hum_ir_j += 1
            else:
                hum_day_j += 1
            if not s1_has_p:
                hum_rescued_imgs += 1
        if j_has_any:
            hum_j_any += 1
        hum_animal_imgs += int(j_has_animal)

        if r["image"] in human_labeled_set:
            hum_lbl_s1_rows.append(r)
            hum_lbl_j_rows.append({"image": r["image"], "gts": r["gts"], "preds": j_preds_for_ap})

    hum_s1_ap = _match_ap_per_class(hum_lbl_s1_rows, target_cls=1)
    hum_j_ap = _match_ap_per_class(hum_lbl_j_rows, target_cls=1)

    # 3. Archive Animal Domain (image-level animal survival + false-person rate + GT box recall)
    arch_with_gt = 0
    arch_s1_has_animal = arch_j_has_animal = arch_j_false_person = 0
    arch_gt_boxes = arch_s1_tp_boxes = arch_j_tp_boxes = 0
    for i, r in enumerate(archive_rows):
        gts = r.get("gts") or []
        if not gts:
            continue
        arch_with_gt += 1
        gt_boxes = np.array([g["xyxy"] for g in gts], dtype=np.float32)
        gt_cls0 = np.zeros(len(gt_boxes), dtype=np.int64)
        arch_gt_boxes += len(gt_boxes)

        s1_a_boxes = []
        j_a_boxes = []
        j_has_p = False
        for j, p in enumerate(r.get("proposals") or []):
            # Note: archive_proposals only kept s1_cls == 0 (animal)
            conf = float(p["conf"])
            if conf >= conf_s1:
                s1_a_boxes.append(p["xyxy"])
            p_bg, p_per = archive_s2[(i, j)][:2]
            lbl, _ = route_box(
                0, conf, p_bg, p_per,
                conf_s1=conf_s1, person_direct_conf=person_direct_conf,
                theta_bg=theta_bg, theta_person=theta_person, protect_person=protect_person,
            )
            if lbl == "animal":
                j_a_boxes.append(p["xyxy"])
            elif lbl == "person":
                j_has_p = True

        if s1_a_boxes:
            arch_s1_has_animal += 1
            pb = np.array(s1_a_boxes, dtype=np.float32)
            tp = match_predictions_to_gt(pb, np.zeros(len(pb), dtype=np.int64), gt_boxes, gt_cls0, np.array([0.50], dtype=np.float32))
            arch_s1_tp_boxes += int(tp[:, 0].sum())
        if j_a_boxes:
            arch_j_has_animal += 1
            pb = np.array(j_a_boxes, dtype=np.float32)
            tp = match_predictions_to_gt(pb, np.zeros(len(pb), dtype=np.int64), gt_boxes, gt_cls0, np.array([0.50], dtype=np.float32))
            arch_j_tp_boxes += int(tp[:, 0].sum())
        if j_has_p:
            arch_j_false_person += 1

    n_emp = max(len(empty_rows), 1)
    n_hum = max(len(human_rows), 1)
    n_arch = max(arch_with_gt, 1)
    n_arch_gt = max(arch_gt_boxes, 1)

    return {
        "params": {
            "conf_s1": conf_s1,
            "person_direct_conf": person_direct_conf,
            "theta_bg": theta_bg,
            "theta_person": theta_person,
            "protect_person": protect_person,
        },
        "empty_domain": {
            "images": len(empty_rows),
            "stage1_only_empty_acc": round(emp_s1_clean / n_emp, 5),
            "joint_empty_acc": round(emp_j_clean / n_emp, 5),
            "empty_acc_gain_pt": round(100.0 * (emp_j_clean - emp_s1_clean) / n_emp, 3),
            "joint_fpr_pct": round(100.0 * (1.0 - emp_j_clean / n_emp), 3),
            "joint_fp_animal_imgs": emp_j_fp_animal,
            "joint_fp_person_imgs": emp_j_fp_person,
            "day_empty_acc": round(emp_day_j_clean / max(emp_day_tot, 1), 5),
            "ir_empty_acc": round(emp_ir_j_clean / max(emp_ir_tot, 1), 5),
            "day_images": emp_day_tot,
            "ir_images": emp_ir_tot,
        },
        "human_domain": {
            "all_images": len(human_rows),
            "stage1_only_person_img_recall": round(hum_s1_rec / n_hum, 5),
            "joint_person_img_recall": round(hum_j_rec / n_hum, 5),
            "person_img_recall_gain_pt": round(100.0 * (hum_j_rec - hum_s1_rec) / n_hum, 3),
            "joint_any_box_img_recall": round(hum_j_any / n_hum, 5),
            "stage2_rescued_person_imgs": hum_rescued_imgs,
            "stage2_lost_person_imgs": hum_s1_rec + hum_rescued_imgs - hum_j_rec,
            "joint_animal_imgs": hum_animal_imgs,
            "day_images": hum_day_tot,
            "day_s1_recall": round(hum_day_s1 / max(hum_day_tot, 1), 5),
            "day_joint_recall": round(hum_day_j / max(hum_day_tot, 1), 5),
            "ir_images": hum_ir_tot,
            "ir_s1_recall": round(hum_ir_s1 / max(hum_ir_tot, 1), 5),
            "ir_joint_recall": round(hum_ir_j / max(hum_ir_tot, 1), 5),
            "labeled_images": len(hum_lbl_s1_rows),
            "stage1_person_ap50": hum_s1_ap["ap50"],
            "joint_person_ap50": hum_j_ap["ap50"],
            "stage1_person_ap50_95": hum_s1_ap["ap50_95"],
            "joint_person_ap50_95": hum_j_ap["ap50_95"],
        },
        "animal_domain_gating": {
            "animal_images_with_gt": arch_with_gt,
            "gt_boxes": arch_gt_boxes,
            "stage1_animal_img_recall": round(arch_s1_has_animal / n_arch, 5),
            "joint_animal_img_recall": round(arch_j_has_animal / n_arch, 5),
            "animal_img_recall_delta_pt": round(100.0 * (arch_j_has_animal - arch_s1_has_animal) / n_arch, 3),
            "stage1_box_recall_at_iou50": round(arch_s1_tp_boxes / n_arch_gt, 5),
            "joint_box_recall_at_iou50": round(arch_j_tp_boxes / n_arch_gt, 5),
            "joint_false_person_from_s1_animal_pct": round(100.0 * arch_j_false_person / n_arch, 3),
        },
    }


def load_joint_model(path, registry, cache_dir, device):
    """Use the same frozen visual encoder for joint evaluation and feature training."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    if int(cfg.get("num_extra_classes", 2)) != 2:
        raise ValueError("Joint evaluation requires both background and person outputs")
    model = build_stage2_from_registry(
        registry, backbone_name=cfg.get("backbone", "dinov2-reg-base"), pretrained=False,
        cache_dir=cache_dir, embed_dim=int(cfg.get("embed_dim", 512)),
        sp_emb_dim=int(cfg.get("sp_emb_dim", 64)), dropout=0.0, num_extra_classes=2,
    )
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"], strict=True)
    return model.eval().to(device), cfg, ckpt.get("epoch")


def evaluate_animal_domain(report, archive_rows, archive_s2, schema, train_counts, scoring,
                           *, logits=None, weight=0.):
    # AP over all proposals, then the historical gate and an actual operating point.
    # Index the probabilities again after filtering to keep each crop paired with its box.
    # Preserve the historic alpha095 report keys for the default configuration.
    alpha = scoring["alpha"]
    tag = f"{alpha:.2f}" if round(alpha, 2) == alpha else str(alpha)
    prefix = "archive_animal_alpha" + tag.replace(".", "")
    for name, cutoff, bg_limit in (
        (f"{prefix}_ungated", 0.0, None),
        (f"{prefix}_hard_gated_bg050_per050", 0.0, 0.50),
        (f"{prefix}_conf020_bg070_per050", 0.20, 0.70),
    ):
        filtered, scores = [], {}
        selected = {} if logits is not None else None
        for i, row in enumerate(archive_rows):
            props = []
            for j, prop in enumerate(row["proposals"]):
                bg, person, sp, gender, age = archive_s2[(i, j)]
                if prop["conf"] < cutoff or (bg_limit is not None and (bg >= bg_limit or person >= 0.50)):
                    continue
                scores[(i, len(props))] = (min(1.0, bg + person), sp, gender, age)
                if selected is not None:
                    selected[i, len(props)] = logits[i, j]
                props.append(prop)
            filtered.append({**row, "proposals": props})
        report[name] = evaluate_cascade_records(
            filtered, scores, schema=schema, train_class_counts=train_counts, box_diagnostics=True,
            class_diagnostics=(bg_limit is None), head_logits=selected, head_weight=weight, **scoring
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-weights", type=Path, required=True)
    parser.add_argument("--stage2-ckpt", type=Path, required=True)
    parser.add_argument("--stage1-dataset-dir", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--archive-proposals", type=Path, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--s2-batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-props-dir", type=Path, default=None)
    parser.add_argument("--protect-person", action="store_true", help="Keep Stage-1 person detections above the cutoff")
    parser.add_argument("--by-origin", action="store_true", help="Report photo and video top-1 exact recall separately")
    parser.add_argument("--exact-head", type=Path, help="Optional train-only linear classifier")
    parser.add_argument("--head-weight", type=float, default=0.)
    parser.add_argument("--head-prior-power", type=float, default=0.)
    parser.add_argument("--head-species-weight", type=float, default=0.)
    parser.add_argument("--head-support", type=float, default=0.)
    parser.add_argument("--train-features", type=Path, help="Training shards for the optional neighbor lookup")
    parser.add_argument("--neighbor-weight", type=float, default=0.)
    parser.add_argument("--neighbor-prior", choices=["age", "exact", "mixed"])
    parser.add_argument("--archive-cache", type=Path,
                        help="Save held-out features and probabilities for offline scoring, never for fitting")
    parser.add_argument("--reuse-props", action="store_true", help="Explicitly reuse matching saved empty and human predictions")
    parser.add_argument("--species-prior-power", type=float, default=0.0)
    parser.add_argument("--attribute-score-power", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.95, help="Detector weight in animal ranking, independent of routing")
    args = parser.parse_args()
    if not 0 <= args.head_weight <= 1 or (args.exact_head is None) != (args.head_weight == 0):
        parser.error("Provide --exact-head and a positive --head-weight together")
    if (args.head_prior_power or args.head_species_weight or args.head_support) and not args.exact_head:
        parser.error("Prior correction or species pooling requires --exact-head")
    if (bool(args.train_features) != bool(args.neighbor_weight) or (args.train_features and not args.exact_head)
            or (args.neighbor_prior and not args.train_features)):
        parser.error("Neighbor scoring requires --train-features, --neighbor-weight and --exact-head")
    if args.reuse_props and not args.save_props_dir:
        parser.error("--reuse-props requires --save-props-dir")
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0, 1]")

    from ultralytics import YOLO

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device_str = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

    if rank == 0:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.save_props_dir:
            args.save_props_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        torch.distributed.barrier()

    ds_dir = args.stage1_dataset_dir
    empty_cache = (args.save_props_dir / "val_empty_s1v2.jsonl.gz") if args.save_props_dir else None
    human_cache = (args.save_props_dir / "val_human_all_s1v2.jsonl.gz") if args.save_props_dir else None

    if args.reuse_props:
        empty_rows = read_jsonl_gz(empty_cache) if rank == 0 else []
        human_rows = read_jsonl_gz(human_cache) if rank == 0 else []
    else:
        s1_model = YOLO(str(args.stage1_weights), task="detect")
        empty_imgs = _load_image_list(ds_dir / "val_empty.txt")
        human_imgs = _load_image_list(ds_dir / "val_human_all.txt")
        empty_rows = _gather_rows(
            _predict_list_sharded(
                s1_model, empty_imgs, imgsz=args.imgsz, conf=0.05, iou=0.65, max_det=40,
                batch_size=args.batch_size, device=device_str, rank=rank, world_size=world_size,
                read_gts=False, tag="joint-empty", include_ir=True,
            ),
            args.out.parent / "_tmp_j_emp", rank, world_size,
        )
        human_rows = _gather_rows(
            _predict_list_sharded(
                s1_model, human_imgs, imgsz=args.imgsz, conf=0.05, iou=0.65, max_det=40,
                batch_size=args.batch_size, device=device_str, rank=rank, world_size=world_size,
                read_gts=True, tag="joint-human", include_ir=True,
            ),
            args.out.parent / "_tmp_j_hum", rank, world_size,
        )
        if rank == 0 and empty_cache and human_cache:
            write_jsonl_gz(empty_cache, empty_rows)
            write_jsonl_gz(human_cache, human_rows)
        del s1_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if world_size > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

    if rank != 0:
        return

    t0 = time.time()
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    schema = build_attribute_schema(registry)
    train_counts = json.loads((args.frozen / "class-counts.json").read_bytes())["train"]["images"]
    archive_rows = read_jsonl_gz(args.archive_proposals)
    if args.by_origin:
        attach_archive_origins(args.frozen, archive_rows)
    human_labeled_set = {str(p) for p in _load_image_list(ds_dir / "val_human_labeled.txt")}

    for rows, filename in ((empty_rows, "val_empty.txt"), (human_rows, "val_human_all.txt")):
        expected = _load_image_list(ds_dir / filename)
        if len(rows) != len(expected) or {r["image"] for r in rows} != set(map(str, expected)):
            raise ValueError(f"Missing or mismatched predictions for {filename}")
    expected_archive = _load_image_list(args.frozen / "test-archive.txt")
    if (len(archive_rows) != len(expected_archive)
            or {Path(r["image"]) for r in archive_rows} != set(expected_archive)):
        raise ValueError("Archive proposals do not cover the frozen test-archive split")
    if not human_labeled_set.issubset({r["image"] for r in human_rows}):
        raise ValueError("Some labeled human images are missing from the full human split")
    if any(p.get("s1_cls") != 0 for row in archive_rows for p in row["proposals"]):
        raise ValueError("Archive must contain only Cascade v2 animal proposals")
    device = torch.device(device_str)
    s2_model, cfg, epoch = load_joint_model(args.stage2_ckpt, registry, args.cache_dir, device)

    out_size = int(cfg.get("imgsz", 224))
    ctx_margin = float(cfg.get("context_margin", 0.12))

    print(f"[joint-s2] Inferring Stage-2 on val_empty ({len(empty_rows)} imgs)...", flush=True)
    empty_s2 = infer_stage2_detailed(
        s2_model, empty_rows, prop_key="preds", out_size=out_size, context_margin=ctx_margin,
        batch_size=args.s2_batch, workers=args.workers, device=device, keep_full_probs=False,
    )
    print(f"[joint-s2] Inferring Stage-2 on val_human_all ({len(human_rows)} imgs)...", flush=True)
    human_s2 = infer_stage2_detailed(
        s2_model, human_rows, prop_key="preds", out_size=out_size, context_margin=ctx_margin,
        batch_size=args.s2_batch, workers=args.workers, device=device, keep_full_probs=False,
    )
    print(f"[joint-s2] Inferring Stage-2 on archive ({len(archive_rows)} imgs)...", flush=True)
    features = []
    if args.archive_cache or args.exact_head:
        hook = s2_model.backbone.register_forward_hook(
            lambda _model, _inputs, out: features.append(out.detach().half().cpu().numpy())
        )
    try:
        archive_s2 = infer_stage2_detailed(
            s2_model, archive_rows, prop_key="proposals", out_size=out_size, context_margin=ctx_margin,
            batch_size=args.s2_batch, workers=args.workers, device=device, keep_full_probs=True,
        )
    finally:
        if args.archive_cache or args.exact_head:
            hook.remove()
    if args.archive_cache:
        save_archive_cache(args.archive_cache, args, archive_rows, archive_s2, features)
        if not args.exact_head:
            features.clear()
    print(f"[joint-s2] Stage-2 inference done in {time.time()-t0:.1f}s", flush=True)

    # Operating points sweep across (conf_s1, theta_bg)
    sweep_configs = [
        (0.20, 0.45, 0.40, 0.50),
        (0.20, 0.45, 0.50, 0.50),
        (0.20, 0.45, 0.60, 0.50),
        (0.20, 0.45, 0.70, 0.50),
        (0.20, 0.45, 0.80, 0.50),
        (0.25, 0.45, 0.40, 0.50),
        (0.25, 0.45, 0.50, 0.50),
        (0.25, 0.45, 0.60, 0.50),
        (0.30, 0.45, 0.50, 0.50),
        (0.30, 0.45, 0.60, 0.50),
    ]
    operating_points = []
    for conf_s1, p_direct, th_bg, th_per in sweep_configs:
        op = evaluate_joint_operating_point(
            empty_rows, empty_s2, human_rows, human_s2, human_labeled_set, archive_rows, archive_s2,
            conf_s1=conf_s1, person_direct_conf=p_direct, theta_bg=th_bg, theta_person=th_per,
            protect_person=args.protect_person,
        )
        operating_points.append(op)
        e, h, a = op["empty_domain"], op["human_domain"], op["animal_domain_gating"]
        print(
            f"[OP conf={conf_s1:.2f} th_bg={th_bg:.2f} th_per={th_per:.2f}] "
            f"EmptyAcc: {e['stage1_only_empty_acc']*100:.2f}% -> {e['joint_empty_acc']*100:.2f}% ({e['empty_acc_gain_pt']:+.2f}pt) | "
            f"HumanRec: {h['stage1_only_person_img_recall']*100:.2f}% -> {h['joint_person_img_recall']*100:.2f}% "
            f"(+{h['stage2_rescued_person_imgs']} rescued, Day={h['day_joint_recall']*100:.1f}%, IR={h['ir_joint_recall']*100:.1f}%, AP50={h['joint_person_ap50']:.4f}) | "
            f"AnimalImgRec: {a['stage1_animal_img_recall']*100:.2f}% -> {a['joint_animal_img_recall']*100:.2f}% "
            f"({a['animal_img_recall_delta_pt']:+.2f}pt, BoxR@50={a['joint_box_recall_at_iou50']*100:.2f}%, FP_per={a['joint_false_person_from_s1_animal_pct']:.3f}%)",
            flush=True,
        )

    scoring = dict(
        alpha=args.alpha, beta=0.0, species_prior_power=args.species_prior_power,
        attribute_score_power=args.attribute_score_power,
    )
    report = {
        "stage1_weights": str(args.stage1_weights),
        "stage2_ckpt": str(args.stage2_ckpt),
        "archive_proposals": str(args.archive_proposals),
        "reuse_props": args.reuse_props,
        "stage2_epoch": epoch,
        "scoring": scoring,
        "operating_points": operating_points,
    }
    logits = None
    if args.exact_head:
        from pbiomon_stage2_probe import add_neighbors, calibrate_head, exact_logits

        vectors = np.concatenate(features)
        features.clear()
        logits = exact_logits(args.exact_head, vectors, list(archive_s2),
                              checksum(args.stage2_ckpt), args.frozen, predictions=archive_s2)
        logits, archive_s2 = calibrate_head(args.exact_head, args.frozen, logits, archive_s2, schema, scoring,
                                            args.head_prior_power, args.head_species_weight, args.head_support)
        report["exact_head"] = dict(path=str(args.exact_head), sha256=checksum(args.exact_head),
                                    weight=args.head_weight, prior_power=args.head_prior_power,
                                    species_weight=args.head_species_weight, support=args.head_support)
        if args.train_features:
            logits = add_neighbors(args.exact_head, args.train_features, args.frozen, vectors, list(archive_s2),
                                   logits, archive_s2, schema, scoring, args.neighbor_weight, args.neighbor_prior)
            report["exact_head"].update(neighbor_weight=args.neighbor_weight, neighbor_prior=args.neighbor_prior,
                                        train_features=str(args.train_features))
    evaluate_animal_domain(report, archive_rows, archive_s2, schema, train_counts, scoring,
                           logits=logits, weight=args.head_weight)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved 3-domain joint evaluation report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
