#!/usr/bin/env python3
"""Multi-GPU auto-labeling & anti-pollution pipeline for image-level human_action photos.

Uses a strong COCO person detector (e.g. yolo11x.pt @ 1280px) paired with an existing
wildlife detector (e.g. B-v4 best_archive.pt) to convert image-level human_action photos
into clean YOLO bounding-box labels while preventing:
  1. Missed humans turning into false background negatives (Bucket C discarded).
  2. Co-occurring animals (e.g. herder with livestock/dog) turning into unlabelled animal
     negatives (clean co-occurrence -> Bucket B dual-class; gray-zone -> Bucket D discarded).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
import torch

import pbiomon_attr_head
from pbiomon_crop_utils import (
    box_iou_matrix,
    is_night_ir_bgr,
    read_jsonl_gz,
    write_jsonl_gz,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

BUCKET_A = "A_pure_person"
BUCKET_B = "B_person_and_animal"
BUCKET_C = "C_lowconf_or_miss"
BUCKET_D = "D_ambiguous_animal"


def _box_rel_area(xyxy: list[float] | tuple[float, float, float, float], w: int, h: int) -> float:
    bw = max(0.0, float(xyxy[2]) - float(xyxy[0]))
    bh = max(0.0, float(xyxy[3]) - float(xyxy[1]))
    denom = max(float(w) * float(h), 1.0)
    return (bw * bh) / denom


def _clip_xyxy(xyxy: list[float], w: int, h: int) -> list[float]:
    x1 = float(np.clip(xyxy[0], 0.0, float(w)))
    y1 = float(np.clip(xyxy[1], 0.0, float(h)))
    x2 = float(np.clip(xyxy[2], 0.0, float(w)))
    y2 = float(np.clip(xyxy[3], 0.0, float(h)))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def classify_human_image_boxes(
    person_dets: list[dict[str, Any]],
    animal_dets: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    *,
    person_conf_keep: float = 0.45,
    person_box_conf: float = 0.35,
    min_box_area: float = 0.0005,
    animal_person_iou_ignore: float = 0.30,
    animal_gray_low: float = 0.30,
    animal_high_keep: float = 0.55,
) -> dict[str, Any]:
    """Bucket a human_action image into A/B/C/D and return kept person/animal boxes.

    Parameters
    ----------
    person_dets:
        List of dicts with keys ``xyxy`` (pixel coords) and ``conf``.
    animal_dets:
        List of dicts with keys ``xyxy`` (pixel coords) and ``conf``.
    """
    valid_persons = [
        {
            "xyxy": _clip_xyxy(d["xyxy"], img_w, img_h),
            "conf": round(float(d["conf"]), 5),
        }
        for d in person_dets
        if float(d["conf"]) >= float(person_box_conf)
        and _box_rel_area(d["xyxy"], img_w, img_h) >= float(min_box_area)
    ]
    valid_persons.sort(key=lambda b: b["conf"], reverse=True)
    max_p_conf = max((float(d["conf"]) for d in person_dets), default=0.0)
    max_valid_p_conf = valid_persons[0]["conf"] if valid_persons else 0.0

    # Filter raw animal candidates by minimum area and gray-low floor first
    cand_animals = [
        {
            "xyxy": _clip_xyxy(d["xyxy"], img_w, img_h),
            "conf": round(float(d["conf"]), 5),
            **({"cls": int(d["cls"])} if "cls" in d else {}),
        }
        for d in animal_dets
        if float(d["conf"]) >= float(animal_gray_low)
        and _box_rel_area(d["xyxy"], img_w, img_h) >= float(min_box_area)
    ]

    if max_valid_p_conf < float(person_conf_keep):
        return {
            "bucket": BUCKET_C,
            "max_person_conf": round(float(max_p_conf), 5),
            "max_non_overlap_animal_conf": round(max((a["conf"] for a in cand_animals), default=0.0), 5),
            "person_boxes": valid_persons,
            "animal_boxes": [],
        }

    # Drop animal boxes that overlap kept person boxes (B-v4 has only 4 human examples and may fire on humans)
    non_overlap_animals: list[dict[str, Any]] = []
    if cand_animals:
        p_arr = np.array([b["xyxy"] for b in valid_persons], dtype=np.float32)
        a_arr = np.array([b["xyxy"] for b in cand_animals], dtype=np.float32)
        ious = box_iou_matrix(a_arr, p_arr).max(axis=1)
        for box, max_iou in zip(cand_animals, ious):
            if float(max_iou) < float(animal_person_iou_ignore):
                non_overlap_animals.append(box)
        non_overlap_animals.sort(key=lambda b: b["conf"], reverse=True)

    max_a_conf = non_overlap_animals[0]["conf"] if non_overlap_animals else 0.0

    if not non_overlap_animals:
        return {
            "bucket": BUCKET_A,
            "max_person_conf": round(float(max_valid_p_conf), 5),
            "max_non_overlap_animal_conf": 0.0,
            "person_boxes": valid_persons,
            "animal_boxes": [],
        }

    has_gray_animal = any(float(a["conf"]) < float(animal_high_keep) for a in non_overlap_animals)
    if has_gray_animal:
        return {
            "bucket": BUCKET_D,
            "max_person_conf": round(float(max_valid_p_conf), 5),
            "max_non_overlap_animal_conf": round(float(max_a_conf), 5),
            "person_boxes": valid_persons,
            "animal_boxes": non_overlap_animals,
        }

    return {
        "bucket": BUCKET_B,
        "max_person_conf": round(float(max_valid_p_conf), 5),
        "max_non_overlap_animal_conf": round(float(max_a_conf), 5),
        "person_boxes": valid_persons,
        "animal_boxes": non_overlap_animals,
    }


def xyxy_to_yolo_line(cls_id: int, xyxy: list[float], img_w: int, img_h: int) -> str | None:
    if img_w <= 0 or img_h <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(0.0, min(float(img_w), x2) - max(0.0, x1))
    bh = max(0.0, min(float(img_h), y2) - max(0.0, y1))
    if bw <= 1.0 or bh <= 1.0:
        return None
    cx = (max(0.0, x1) + min(float(img_w), x2)) * 0.5 / float(img_w)
    cy = (max(0.0, y1) + min(float(img_h), y2)) * 0.5 / float(img_h)
    wn = bw / float(img_w)
    hn = bh / float(img_h)
    cx = float(np.clip(cx, 0.0, 1.0))
    cy = float(np.clip(cy, 0.0, 1.0))
    wn = float(np.clip(wn, 1e-6, 1.0))
    hn = float(np.clip(hn, 1e-6, 1.0))
    return f"{int(cls_id)} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}"


def list_images(image_dir: Path | None, image_list: Path | None, max_images: int = 0) -> list[Path]:
    paths: list[Path] = []
    if image_list is not None:
        base = image_list.parent
        for line in image_list.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            p = Path(s)
            paths.append(p if p.is_absolute() else (base / p))
    elif image_dir is not None:
        for p in sorted(image_dir.iterdir()):
            if p.is_file() and (p.suffix.lower() in IMAGE_EXTENSIONS or p.suffix == ""):
                paths.append(p)
    else:
        raise ValueError("Must provide either --image-dir or --image-list")
    if max_images > 0:
        paths = paths[:max_images]
    return paths


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    buckets = Counter(r["bucket"] for r in records)
    day_buckets = Counter(r["bucket"] for r in records if not r.get("is_ir", False))
    ir_buckets = Counter(r["bucket"] for r in records if r.get("is_ir", False))

    day_total = sum(day_buckets.values())
    ir_total = sum(ir_buckets.values())

    hist_bins = [0.0, 0.10, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01]
    hist_counts = Counter()
    for r in records:
        c = float(r.get("max_person_conf", 0.0))
        if c <= 0.0:
            hist_counts["0.00 (no_det)"] += 1
            continue
        for lo, hi in zip(hist_bins[:-1], hist_bins[1:]):
            if lo < c <= hi or (lo == 0.0 and c <= hi):
                hist_counts[f"({lo:.2f}, {min(hi, 1.0):.2f}]"] += 1
                break

    accepted_a = buckets[BUCKET_A]
    accepted_ab = buckets[BUCKET_A] + buckets[BUCKET_B]
    avg_p_boxes_a = (
        float(np.mean([len(r["person_boxes"]) for r in records if r["bucket"] == BUCKET_A]))
        if accepted_a > 0
        else 0.0
    )

    def _rates(cnt: Counter, denom: int) -> dict[str, Any]:
        return {
            b: {
                "count": int(cnt[b]),
                "pct": round(100.0 * cnt[b] / max(denom, 1), 2),
            }
            for b in (BUCKET_A, BUCKET_B, BUCKET_C, BUCKET_D)
        }

    return {
        "total_images": total,
        "day_images": day_total,
        "ir_images": ir_total,
        "accepted_A_count": accepted_a,
        "accepted_A_pct": round(100.0 * accepted_a / max(total, 1), 2),
        "accepted_AB_count": accepted_ab,
        "accepted_AB_pct": round(100.0 * accepted_ab / max(total, 1), 2),
        "avg_person_boxes_in_A": round(avg_p_boxes_a, 3),
        "overall_buckets": _rates(buckets, total),
        "day_buckets": _rates(day_buckets, day_total),
        "ir_buckets": _rates(ir_buckets, ir_total),
        "max_person_conf_hist": dict(hist_counts),
    }


def _draw_annotated_tile(rec: dict[str, Any], tile_w: int = 640, tile_h: int = 420) -> np.ndarray | None:
    img = cv2.imread(rec["image"], cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = min(tile_w / max(w, 1), tile_h / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    ox = (tile_w - nw) // 2
    oy = (tile_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    # Green for person boxes, orange/red for animal boxes
    for pb in rec.get("person_boxes", []):
        x1, y1, x2, y2 = [int(round(v * scale)) for v in pb["xyxy"]]
        cv2.rectangle(canvas, (ox + x1, oy + y1), (ox + x2, oy + y2), (0, 230, 60), 2)
        cv2.putText(
            canvas,
            f"P {pb['conf']:.2f}",
            (ox + x1, max(16, oy + y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 60),
            2,
            cv2.LINE_AA,
        )
    for ab in rec.get("animal_boxes", []):
        x1, y1, x2, y2 = [int(round(v * scale)) for v in ab["xyxy"]]
        cv2.rectangle(canvas, (ox + x1, oy + y1), (ox + x2, oy + y2), (0, 140, 255), 2)
        cv2.putText(
            canvas,
            f"A {ab['conf']:.2f}",
            (ox + x1, max(16, oy + y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )

    ir_tag = "IR" if rec.get("is_ir") else "RGB"
    stem = Path(rec["image"]).stem[:10]
    header = f"{rec['bucket'][:1]} | {ir_tag} | maxP={rec['max_person_conf']:.2f} | {stem}"
    cv2.rectangle(canvas, (0, 0), (tile_w, 24), (20, 20, 20), -1)
    cv2.putText(canvas, header, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_qa_montages(records: list[dict[str, Any]], montage_dir: Path, seed: int = 42) -> list[str]:
    montage_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    groups = {
        "montage_A_high.jpg": [r for r in records if r["bucket"] == BUCKET_A and r["max_person_conf"] >= 0.70],
        "montage_A_borderline.jpg": [r for r in records if r["bucket"] == BUCKET_A and 0.45 <= r["max_person_conf"] < 0.65],
        "montage_B_cooccur.jpg": [r for r in records if r["bucket"] == BUCKET_B],
        "montage_C_missed.jpg": [r for r in records if r["bucket"] == BUCKET_C],
        "montage_D_ambiguous.jpg": [r for r in records if r["bucket"] == BUCKET_D],
    }
    created: list[str] = []
    for fname, items in groups.items():
        if not items:
            continue
        rng.shuffle(items)
        # Try to balance RGB and IR in each montage
        rgb_items = [r for r in items if not r.get("is_ir")]
        ir_items = [r for r in items if r.get("is_ir")]
        picked = rgb_items[:8] + ir_items[:8]
        if len(picked) < 16:
            seen = {r["image"] for r in picked}
            for r in items:
                if r["image"] not in seen:
                    picked.append(r)
                    seen.add(r["image"])
                if len(picked) >= 16:
                    break
        tiles = [t for r in picked[:16] if (t := _draw_annotated_tile(r)) is not None]
        if not tiles:
            continue
        cols = 4
        rows = int(np.ceil(len(tiles) / cols))
        th, tw = tiles[0].shape[:2]
        grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for idx, t in enumerate(tiles):
            rr, cc = divmod(idx, cols)
            grid[rr * th : (rr + 1) * th, cc * tw : (cc + 1) * tw] = t
        out_path = montage_dir / fname
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        created.append(str(out_path))
    return created


def write_yolo_labels(
    records: list[dict[str, Any]],
    labels_dir: Path,
    *,
    include_bucket_b: bool = True,
    animal_class_id: int = 0,
    person_class_id: int = 1,
) -> dict[str, int]:
    labels_dir.mkdir(parents=True, exist_ok=True)
    written_a = 0
    written_b = 0
    for rec in records:
        bucket = rec["bucket"]
        if bucket != BUCKET_A and not (include_bucket_b and bucket == BUCKET_B):
            continue
        w, h = int(rec["w"]), int(rec["h"])
        lines: list[str] = []
        for pb in rec["person_boxes"]:
            ln = xyxy_to_yolo_line(person_class_id, pb["xyxy"], w, h)
            if ln:
                lines.append(ln)
        if bucket == BUCKET_B:
            for ab in rec["animal_boxes"]:
                ln = xyxy_to_yolo_line(animal_class_id, ab["xyxy"], w, h)
                if ln:
                    lines.append(ln)
        if not lines:
            continue
        stem = Path(rec["image"]).stem
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if bucket == BUCKET_A:
            written_a += 1
        else:
            written_b += 1
    return {"written_A": written_a, "written_B": written_b}


def merge_autolabel_rescue(
    base_records: list[dict[str, Any]],
    rescue_records: list[dict[str, Any]],
    *,
    rescue_tag: str = "megadetector_rescue",
    allow_buckets: tuple[str, ...] = (BUCKET_A,),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Promote base Bucket-C records that were cleanly rescued into `allow_buckets` by a second teacher."""
    rescue_by_img = {r["image"]: r for r in rescue_records}
    merged: list[dict[str, Any]] = []
    rescued_total = 0
    rescued_ir = 0
    rescued_day = 0
    for rec in base_records:
        if rec.get("bucket") == BUCKET_C:
            cand = rescue_by_img.get(rec["image"])
            if cand is not None and cand.get("bucket") in allow_buckets and cand.get("person_boxes"):
                promoted = dict(cand)
                promoted["teacher"] = rescue_tag
                merged.append(promoted)
                rescued_total += 1
                if promoted.get("is_ir"):
                    rescued_ir += 1
                else:
                    rescued_day += 1
                continue
        base_copy = dict(rec)
        base_copy.setdefault("teacher", "yolo11x")
        merged.append(base_copy)
    return merged, {
        "rescued_total": rescued_total,
        "rescued_day": rescued_day,
        "rescued_ir": rescued_ir,
    }


def run_autolabel(args: argparse.Namespace) -> None:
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

    all_images = list_images(
        Path(args.image_dir) if args.image_dir else None,
        Path(args.image_list) if args.image_list else None,
        max_images=int(args.max_images),
    )
    shard = all_images[rank::world_size]

    person_model = None
    md_detector = None
    animal_model = None
    if args.teacher_backend == "megadetector":
        from megadetector.detection.pytorch_detector import PTDetector
        from PIL import Image as PILImage

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        md_detector = PTDetector(str(args.person_teacher))
        if torch.cuda.is_available():
            target_dev = torch.device(f"cuda:{local_rank}")
            md_detector.device = target_dev
            md_detector.model.to(target_dev)
    else:
        person_model = YOLO(str(args.person_teacher), task="detect")
        if args.animal_checker:
            pbiomon_attr_head.install_attr_criterion_hook()
            animal_model = YOLO(str(args.animal_checker), task="detect")

    records: list[dict[str, Any]] = []
    t0 = time.time()
    bs = int(args.batch_size)
    # Use a low raw inference threshold so we capture full confidence histogram down to 0.05
    raw_person_conf = min(0.05, float(args.person_box_conf))
    raw_animal_conf = min(0.20, float(args.animal_gray_low))

    if md_detector is not None:
        # MegaDetector v1000 Redwood natively emits BOTH person ('2') and animal ('1') boxes at 1280px
        for idx_i, img_path in enumerate(shard):
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                continue
            h, w = bgr.shape[:2]
            is_ir = bool(is_night_ir_bgr(bgr))
            pil_img = PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = md_detector.generate_detections_one_image(
                pil_img, image_id=str(img_path), detection_threshold=raw_person_conf
            )
            p_dets: list[dict[str, Any]] = []
            a_dets: list[dict[str, Any]] = []
            for det in res.get("detections") or []:
                cat = str(det.get("category", ""))
                conf = float(det.get("conf", 0.0))
                bx, by, bw, bh = det.get("bbox", [0.0, 0.0, 0.0, 0.0])
                xyxy = [bx * w, by * h, (bx + bw) * w, (by + bh) * h]
                if cat == "2":
                    p_dets.append({"xyxy": xyxy, "conf": conf})
                elif cat == "1" and conf >= raw_animal_conf:
                    a_dets.append({"xyxy": xyxy, "conf": conf, "cls": 0})
            classified = classify_human_image_boxes(
                p_dets,
                a_dets,
                w,
                h,
                person_conf_keep=float(args.person_conf_keep),
                person_box_conf=float(args.person_box_conf),
                min_box_area=float(args.min_box_area),
                animal_person_iou_ignore=float(args.animal_person_iou_ignore),
                animal_gray_low=float(args.animal_gray_low),
                animal_high_keep=float(args.animal_high_keep),
            )
            records.append({
                "image": str(img_path),
                "stem": img_path.stem,
                "w": int(w),
                "h": int(h),
                "is_ir": is_ir,
                "teacher": "md_v1000_redwood",
                **classified,
            })
            if rank == 0 and ((idx_i + 1) % 100 == 0 or (idx_i + 1) == len(shard)):
                rate = (idx_i + 1) / max(time.time() - t0, 1e-3)
                print(f"[md-autolabel rank=0] {idx_i + 1}/{len(shard)} imgs ({rate:.1f} img/s/gpu)", flush=True)
    else:
        for start in range(0, len(shard), bs):
            chunk = shard[start : start + bs]
            # Read images once via cv2 so extensionless/corrupt images are handled safely and is_ir is exact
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

            p_results = person_model.predict(
                source=valid_bgrs,
                imgsz=int(args.person_imgsz),
                conf=raw_person_conf,
                iou=0.60,
                classes=[int(args.person_class_index)],
                max_det=30,
                half=torch.cuda.is_available(),
                device=device,
                verbose=False,
            )

            a_results = None
            if animal_model is not None:
                a_results = animal_model.predict(
                    source=valid_bgrs,
                    imgsz=int(args.animal_imgsz),
                    conf=raw_animal_conf,
                    iou=0.65,
                    agnostic_nms=True,
                    max_det=30,
                    half=torch.cuda.is_available(),
                    device=device,
                    verbose=False,
                )

            for idx, (img_path, bgr, pres) in enumerate(zip(valid_paths, valid_bgrs, p_results)):
                h, w = bgr.shape[:2]
                is_ir = bool(is_night_ir_bgr(bgr))

                p_dets: list[dict[str, Any]] = []
                if pres.boxes is not None and len(pres.boxes) > 0:
                    for box, score in zip(
                        pres.boxes.xyxy.detach().cpu().numpy(),
                        pres.boxes.conf.detach().cpu().numpy(),
                    ):
                        p_dets.append({"xyxy": box.tolist(), "conf": float(score)})

                a_dets: list[dict[str, Any]] = []
                if a_results is not None:
                    ares = a_results[idx]
                    if ares.boxes is not None and len(ares.boxes) > 0:
                        for box, score, cid in zip(
                            ares.boxes.xyxy.detach().cpu().numpy(),
                            ares.boxes.conf.detach().cpu().numpy(),
                            ares.boxes.cls.detach().cpu().numpy().astype(int),
                        ):
                            a_dets.append({"xyxy": box.tolist(), "conf": float(score), "cls": int(cid)})

                classified = classify_human_image_boxes(
                    p_dets,
                    a_dets,
                    w,
                    h,
                    person_conf_keep=float(args.person_conf_keep),
                    person_box_conf=float(args.person_box_conf),
                    min_box_area=float(args.min_box_area),
                    animal_person_iou_ignore=float(args.animal_person_iou_ignore),
                    animal_gray_low=float(args.animal_gray_low),
                    animal_high_keep=float(args.animal_high_keep),
                )
                records.append({
                    "image": str(img_path),
                    "stem": img_path.stem,
                    "w": int(w),
                    "h": int(h),
                    "is_ir": is_ir,
                    **classified,
                })

            if rank == 0 and ((start // bs) % 10 == 0 or start + bs >= len(shard)):
                done = min(start + bs, len(shard))
                rate = done / max(time.time() - t0, 1e-3)
                print(f"[autolabel rank=0] {done}/{len(shard)} imgs ({rate:.1f} img/s/gpu)", flush=True)

    merged_path = out_dir / "autolabel_records.jsonl.gz"
    if world_size == 1:
        write_jsonl_gz(merged_path, records)
        all_records = records
    else:
        shard_path = out_dir / f"autolabel_records.jsonl.gz.rank{rank}"
        write_jsonl_gz(shard_path, records)
        torch.distributed.barrier()
        all_records = []
        if rank == 0:
            for r in range(world_size):
                sp = out_dir / f"autolabel_records.jsonl.gz.rank{r}"
                all_records.extend(read_jsonl_gz(sp))
                sp.unlink(missing_ok=True)
            all_records.sort(key=lambda x: x["image"])
            write_jsonl_gz(merged_path, all_records)

    if rank == 0:
        summary = summarize_records(all_records)
        if args.write_labels_dir:
            label_stats = write_yolo_labels(
                all_records,
                Path(args.write_labels_dir),
                include_bucket_b=bool(args.include_bucket_b),
            )
            summary["labels_written"] = label_stats
        if args.montage_dir:
            montages = build_qa_montages(all_records, Path(args.montage_dir))
            summary["qa_montages"] = montages
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if world_size > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auto-label image-level human_action camera-trap photos.")
    p.add_argument("--image-dir", default="")
    p.add_argument("--image-list", default="")
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--person-teacher", default="", help="Path to COCO pretrained YOLO or MegaDetector weights")
    p.add_argument("--teacher-backend", choices=("ultralytics", "megadetector"), default="ultralytics")
    p.add_argument("--person-class-index", type=int, default=0, help="COCO person class index (0)")
    p.add_argument("--person-imgsz", type=int, default=1280)
    p.add_argument("--animal-checker", default="", help="Optional wildlife detector (e.g. B_v4_best_archive.pt)")
    p.add_argument("--animal-imgsz", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--person-conf-keep", type=float, default=0.45)
    p.add_argument("--person-box-conf", type=float, default=0.35)
    p.add_argument("--min-box-area", type=float, default=0.0005)
    p.add_argument("--animal-person-iou-ignore", type=float, default=0.30)
    p.add_argument("--animal-gray-low", type=float, default=0.30)
    p.add_argument("--animal-high-keep", type=float, default=0.55)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--write-labels-dir", default="")
    p.add_argument("--include-bucket-b", action="store_true", default=True)
    p.add_argument("--no-include-bucket-b", dest="include_bucket_b", action="store_false")
    p.add_argument("--montage-dir", default="")
    p.add_argument("--merge-base", default="", help="Optional: merge mode base autolabel_records.jsonl.gz")
    p.add_argument("--merge-rescue", default="", help="Optional: merge mode rescue autolabel_records.jsonl.gz")
    p.add_argument("--merge-tag", default="megadetector_rescue")
    return p.parse_args()


def run_merge_mode(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_recs = read_jsonl_gz(Path(args.merge_base))
    rescue_recs = read_jsonl_gz(Path(args.merge_rescue))
    merged, rescue_stats = merge_autolabel_rescue(base_recs, rescue_recs, rescue_tag=args.merge_tag)
    write_jsonl_gz(out_dir / "autolabel_records.jsonl.gz", merged)
    summary = summarize_records(merged)
    summary["rescue_stats"] = rescue_stats
    if args.write_labels_dir:
        summary["labels_written"] = write_yolo_labels(
            merged, Path(args.write_labels_dir), include_bucket_b=bool(args.include_bucket_b)
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    _args = parse_args()
    if _args.merge_base and _args.merge_rescue:
        run_merge_mode(_args)
    else:
        run_autolabel(_args)
