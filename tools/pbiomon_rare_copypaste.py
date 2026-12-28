#!/usr/bin/env python3
"""Generate modality-aligned (day/night IR) rare-class Copy-Paste samples from train-only frozen data."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
import random
import threading

from pbiomon_train import TRAIN_IMAGE_SIZE, check_file, checksum, local_child, write_json


DAY_COLOR = "day_color"
NIGHT_IR = "night_ir"
DEFAULT_CHROMA_THRESHOLD = 8.0


def classify_modality(image_bgr, chroma_threshold=DEFAULT_CHROMA_THRESHOLD):
    import numpy as np

    if image_bgr.ndim == 2 or image_bgr.shape[2] == 1:
        return NIGHT_IR
    chroma = image_bgr.max(axis=2).astype(np.float32) - image_bgr.min(axis=2).astype(np.float32)
    return NIGHT_IR if float(chroma.mean()) < float(chroma_threshold) else DAY_COLOR


def resize_long_edge(image_bgr, max_edge):
    import cv2

    if max_edge <= 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return image_bgr
    scale = float(max_edge) / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def parse_yolo_label(label_path):
    boxes = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        if bw <= 0 or bh <= 0:
            continue
        boxes.append((cid, cx, cy, bw, bh))
    return boxes


def make_superellipse_mask(h, w, *, power=4.0, feather_ratio=0.10):
    import cv2
    import numpy as np

    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    dist = (np.abs(xx) ** power + np.abs(yy) ** power) ** (1.0 / power)
    inner = max(0.5, 1.0 - 2.0 * float(feather_ratio))
    alpha = np.clip((1.0 - dist) / max(1e-4, 1.0 - inner), 0.0, 1.0)
    k = max(3, int(round(min(h, w) * feather_ratio)) | 1)
    if k >= 3:
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        peak = float(alpha.max())
        if peak > 1e-4:
            alpha = np.clip(alpha / peak, 0.0, 1.0)
    return alpha.astype(np.float32)


def make_grabcut_mask(patch_bgr, inner_rect):
    import cv2
    import numpy as np

    h, w = patch_bgr.shape[:2]
    x, y, rw, rh = inner_rect
    if rw < 8 or rh < 8 or w < 12 or h < 12:
        return None
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(patch_bgr, mask, (x, y, rw, rh), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg_crop = fg[y:y + rh, x:x + rw]
    ratio = float(fg_crop.mean())
    if not (0.15 <= ratio <= 0.95):
        return None
    k = max(3, int(round(min(rh, rw) * 0.06)) | 1)
    return cv2.GaussianBlur(fg_crop, (k, k), 0).astype(np.float32)


def boxes_overlap(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def blend_patch(bg_bgr, fg_bgr, alpha, x1, y1, *, brightness_blend=0.15, modality=None, local_luma_align=False):
    import numpy as np

    h, w = fg_bgr.shape[:2]
    roi = bg_bgr[y1:y1 + h, x1:x1 + w].astype(np.float32)
    fg = fg_bgr.astype(np.float32)
    eff_blend = float(brightness_blend)
    if local_luma_align:
        eff_blend = max(eff_blend, 0.45 if modality == NIGHT_IR else 0.25)
    if eff_blend > 0.0:
        fg_mask = alpha > 0.30
        if fg_mask.any():
            fg_luma = float(fg[fg_mask].mean())
            ring_mask = (alpha > 0.02) & (alpha <= 0.30)
            bg_luma = float(roi[ring_mask].mean()) if ring_mask.any() else float(roi.mean())
        else:
            fg_luma = float(fg.mean())
            bg_luma = float(roi.mean())
        if fg_luma > 1.0:
            target_luma = fg_luma * (1.0 - eff_blend) + bg_luma * eff_blend
            gain = max(0.70, min(1.35, target_luma / fg_luma))
            fg = np.clip(fg * gain, 0.0, 255.0)
            if local_luma_align and modality == NIGHT_IR and fg_mask.any():
                # Gently align grayscale contrast on IR images to eliminate "glowing sticker" edges.
                fg_std = float(fg[fg_mask].std())
                bg_std = float(roi.std())
                if fg_std > 4.0 and bg_std > 4.0:
                    std_ratio = max(0.75, min(1.25, (fg_std * 0.7 + bg_std * 0.3) / fg_std))
                    fg_mean = float(fg[fg_mask].mean())
                    fg = np.clip((fg - fg_mean) * std_ratio + fg_mean, 0.0, 255.0)
    a3 = alpha[:, :, None]
    blended = fg * a3 + roi * (1.0 - a3)
    bg_bgr[y1:y1 + h, x1:x1 + w] = np.clip(blended, 0.0, 255.0).astype(np.uint8)


def select_rare_and_attr_targets(
    classes: list[dict],
    train_class_counts: dict[int, int],
    *,
    max_class_images: int = 50,
    target_per_class: int = 30,
    attr_max_class_images: int = 0,
    attr_target_per_class: int = 0,
) -> tuple[dict[int, int], set[int]]:
    """Return {class_id: desired_total_instances} and the subset of attribute-scarce class IDs."""
    targets: dict[int, int] = {}
    attr_scarce: set[int] = set()
    for cid, cnt in train_class_counts.items():
        if 0 < cnt < int(max_class_images):
            targets[cid] = int(target_per_class)
    if int(attr_max_class_images) > 0 and int(attr_target_per_class) > 0:
        for row in classes:
            cid = int(row["id"])
            cnt = train_class_counts.get(cid, 0)
            if not (0 < cnt < int(attr_max_class_images)):
                continue
            age = row.get("age")
            gender = row.get("gender")
            is_scarce_attr = age in ("亚成体", "幼体") or gender in ("雄性", "雌性")
            if is_scarce_attr:
                attr_scarce.add(cid)
                targets[cid] = max(targets.get(cid, 0), int(attr_target_per_class))
    return targets, attr_scarce


def generate_rare_copypaste(
    frozen_dir,
    out_dir,
    *,
    max_class_images=50,
    target_per_class=30,
    attr_max_class_images=0,
    attr_target_per_class=0,
    local_luma_align=False,
    max_per_source=12,
    max_images=20000,
    min_box_px=24,
    max_box_area_ratio=0.65,
    scale_range=(0.6, 1.4),
    watermark_margin=0.08,
    objects_per_image=(1, 2),
    mask_mode="ellipse_feather",
    output_imgsz=TRAIN_IMAGE_SIZE,
    chroma_threshold=DEFAULT_CHROMA_THRESHOLD,
    seed=0,
    max_backgrounds_per_modality=5000,
    workers=None,
):
    import cv2

    num_workers = max(1, int(workers if workers is not None else min(16, os.cpu_count() or 4)))

    if mask_mode not in ("ellipse_feather", "grabcut"):
        raise ValueError(f"Unsupported mask_mode: {mask_mode}")
    if not (0.0 <= watermark_margin < 0.35):
        raise ValueError("watermark_margin must be in [0.0, 0.35)")
    frozen_root = Path(frozen_dir).resolve()
    out_root = Path(out_dir).resolve()
    if out_root == frozen_root or frozen_root in out_root.parents:
        raise ValueError("Output directory must be outside the frozen dataset")

    receipt_path = frozen_root / "receipt.json"
    dataset_receipt_sha = checksum(receipt_path)
    seal = json.loads(receipt_path.read_bytes())
    if seal.get("status") != "frozen":
        raise ValueError(f"Dataset is not frozen: {receipt_path}")
    for required in ("manifest.jsonl.gz", "class-counts.json", "classes.json"):
        check_file(local_child(frozen_root, required), seal["files"][required])

    class_counts = json.loads((frozen_root / "class-counts.json").read_bytes())
    classes_reg = json.loads((frozen_root / "classes.json").read_bytes())
    train_class_counts = {int(k): int(v) for k, v in class_counts["train"]["images"].items()}
    class_targets, attr_scarce_classes = select_rare_and_attr_targets(
        classes_reg,
        train_class_counts,
        max_class_images=max_class_images,
        target_per_class=target_per_class,
        attr_max_class_images=attr_max_class_images,
        attr_target_per_class=attr_target_per_class,
    )
    rare_classes = set(class_targets)

    # Step 1: Scan ONLY split=="train" entries for rare-class source images and verified background images.
    rare_source_rows = []
    bg_candidates = []
    with gzip.open(frozen_root / "manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            cids = [int(c) for c in (row.get("class_ids") or [])]
            if not cids:
                bg_candidates.append(row)
            elif any(c in rare_classes for c in cids):
                rare_source_rows.append(row)

    if not bg_candidates:
        raise ValueError("No train background (no_target) images found in frozen manifest")
    if not rare_source_rows:
        raise ValueError("No rare-class train images matched max_class_images")

    rng = random.Random(int(seed))
    rng.shuffle(bg_candidates)

    # Step 2: Classify train background images into day_color / night_ir pools (parallel, deterministic order).
    def _classify_bg_row(row):
        img_path = local_child(frozen_root, row["image"])
        flag = (
            cv2.IMREAD_REDUCED_COLOR_4
            if img_path.suffix.lower() in (".jpg", ".jpeg") and img_path.stat().st_size > 200_000
            else cv2.IMREAD_COLOR
        )
        img = cv2.imread(str(img_path), flag)
        if img is None and flag != cv2.IMREAD_COLOR:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        mod = classify_modality(img, chroma_threshold=chroma_threshold)
        return {"key": row["key"], "image": str(img_path), "modality": mod}

    bg_pools = {DAY_COLOR: [], NIGHT_IR: []}
    chunk_size = 512
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for start in range(0, len(bg_candidates), chunk_size):
            if all(len(p) >= max_backgrounds_per_modality for p in bg_pools.values()):
                break
            batch = bg_candidates[start:start + chunk_size]
            for item in pool.map(_classify_bg_row, batch):
                if item is None:
                    continue
                mod = item["modality"]
                if len(bg_pools[mod]) < max_backgrounds_per_modality:
                    bg_pools[mod].append(item)

    if not (bg_pools[DAY_COLOR] or bg_pools[NIGHT_IR]):
        raise ValueError("Unable to decode any train background images")

    # Step 3: Build per-class crop inventory (train-only, parallel deterministic scan).
    def _scan_rare_row(row):
        img_path = local_child(frozen_root, row["image"])
        lbl_path = local_child(frozen_root, row["label"])
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            return [], []
        ih, iw = img.shape[:2]
        mod = classify_modality(img, chroma_threshold=chroma_threshold)
        strict_items = []
        fallback_items = []
        for box_idx, (cid, cx, cy, bw, bh) in enumerate(parse_yolo_label(lbl_path)):
            if cid not in rare_classes:
                continue
            pw, ph = bw * iw, bh * ih
            area_ratio = bw * bh
            x1 = max(0, int(math.floor((cx - bw / 2.0) * iw)))
            y1 = max(0, int(math.floor((cy - bh / 2.0) * ih)))
            x2 = min(iw, int(math.ceil((cx + bw / 2.0) * iw)))
            y2 = min(ih, int(math.ceil((cy + bh / 2.0) * ih)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            entry = {
                "class_id": cid,
                "source_key": row["key"],
                "source_image": str(img_path),
                "box_index": box_idx,
                "xyxy": [x1, y1, x2, y2],
                "rel_wh": [bw, bh],
                "modality": mod,
            }
            fallback_items.append((cid, entry))
            if min(pw, ph) >= min_box_px and area_ratio <= max_box_area_ratio:
                strict_items.append((cid, entry))
        return strict_items, fallback_items

    strict_crops = defaultdict(list)
    fallback_crops = defaultdict(list)
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for strict_items, fallback_items in pool.map(_scan_rare_row, rare_source_rows):
            for cid, entry in fallback_items:
                fallback_crops[cid].append(entry)
            for cid, entry in strict_items:
                strict_crops[cid].append(entry)

    # Step 4: Plan target synthetic instances per rare class respecting target_per_class & max_per_source.
    planned_instances = {DAY_COLOR: [], NIGHT_IR: []}
    skipped_classes = []
    for cid in sorted(rare_classes):
        pool = strict_crops[cid] or fallback_crops[cid]
        if not pool:
            skipped_classes.append(cid)
            continue
        existing = train_class_counts[cid]
        needed = max(0, int(class_targets[cid]) - existing)
        capped = min(needed, len(pool) * int(max_per_source))
        if capped <= 0:
            continue
        order = list(pool)
        rng.shuffle(order)
        for i in range(capped):
            item = order[i % len(order)]
            planned_instances[item["modality"]].append(item)

    for mod in (DAY_COLOR, NIGHT_IR):
        rng.shuffle(planned_instances[mod])

    # Step 5: Composite synthetic images into standard Ultralytics layout (deterministic planning + parallel execution).
    images_dir = out_root / "images" / "train"
    labels_dir = out_root / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    min_obj, max_obj = int(objects_per_image[0]), int(objects_per_image[1])
    if min_obj < 1 or max_obj < min_obj:
        raise ValueError("Invalid objects_per_image range")

    planned_tasks = []
    for mod in (DAY_COLOR, NIGHT_IR):
        queue = planned_instances[mod]
        if not queue:
            continue
        bg_pool = bg_pools[mod]
        used_fallback_mod = False
        if not bg_pool:
            other = NIGHT_IR if mod == DAY_COLOR else DAY_COLOR
            bg_pool = bg_pools[other]
            used_fallback_mod = True
        idx = 0
        while idx < len(queue) and len(planned_tasks) < int(max_images):
            want = min(rng.randint(min_obj, max_obj), len(queue) - idx)
            chosen = queue[idx:idx + want]
            idx += want
            bg_entry = bg_pool[rng.randrange(len(bg_pool))]
            task_seed = rng.randrange(1 << 31)
            planned_tasks.append((len(planned_tasks) + 1, mod, used_fallback_mod, bg_entry, chosen, task_seed))

    tls = threading.local()

    def read_source_cached(path_str):
        cache = getattr(tls, "src_cache", None)
        if cache is None:
            cache = {}
            tls.src_cache = cache
        if path_str not in cache:
            if len(cache) > 32:
                cache.clear()
            cache[path_str] = cv2.imread(path_str, cv2.IMREAD_COLOR)
        return cache[path_str]

    def _composite_task(task):
        task_idx, mod, used_fallback_mod, bg_entry, chosen, task_seed = task
        trng = random.Random(task_seed)
        bg_raw = cv2.imread(bg_entry["image"], cv2.IMREAD_COLOR)
        if bg_raw is None:
            return None
        canvas = resize_long_edge(bg_raw, int(output_imgsz)).copy()
        ch, cw = canvas.shape[:2]

        placed_boxes = []
        label_lines = []
        inst_meta = []
        local_gc_fallbacks = 0
        for item in chosen:
            src_img = read_source_cached(item["source_image"])
            if src_img is None:
                continue
            sx1, sy1, sx2, sy2 = item["xyxy"]
            crop = src_img[sy1:sy2, sx1:sx2]
            if crop.size == 0:
                continue

            scale_mul = trng.uniform(float(scale_range[0]), float(scale_range[1]))
            raw_rel_w, raw_rel_h = item["rel_wh"]
            aspect = float(crop.shape[1]) / max(1.0, float(crop.shape[0]))
            tw = int(round(raw_rel_w * cw * scale_mul))
            th = int(round(raw_rel_h * ch * scale_mul))
            min_dim = max(16, int(round(min(cw, ch) * 0.06)))
            max_w = max(min_dim, int(round(cw * 0.55)))
            max_h = max(min_dim, int(round(ch * 0.55)))
            tw = max(min_dim, min(max_w, tw))
            th = max(min_dim, min(max_h, int(round(tw / max(0.1, aspect)))))
            if th > max_h:
                th = max_h
                tw = max(min_dim, min(max_w, int(round(th * aspect))))
            if tw >= cw or th >= ch:
                continue

            y_low = int(math.ceil(ch * watermark_margin))
            y_high = int(math.floor(ch * (1.0 - watermark_margin))) - th
            if y_high < y_low:
                y_low = 0
                y_high = ch - th
            x_high = cw - tw
            if x_high < 0 or y_high < y_low:
                continue

            placed = None
            for _ in range(25):
                px1 = trng.randint(0, x_high)
                py1 = trng.randint(y_low, y_high)
                cand = (px1, py1, px1 + tw, py1 + th)
                if all(not boxes_overlap(cand, existing_b) for existing_b in placed_boxes):
                    placed = cand
                    break
            if placed is None:
                continue

            if trng.random() < 0.5:
                crop = cv2.flip(crop, 1)

            alpha = None
            if mask_mode == "grabcut":
                pad_x = max(4, int(round((sx2 - sx1) * 0.08)))
                pad_y = max(4, int(round((sy2 - sy1) * 0.08)))
                gx1 = max(0, sx1 - pad_x)
                gy1 = max(0, sy1 - pad_y)
                gx2 = min(src_img.shape[1], sx2 + pad_x)
                gy2 = min(src_img.shape[0], sy2 + pad_y)
                ext = src_img[gy1:gy2, gx1:gx2]
                rect = (sx1 - gx1, sy1 - gy1, sx2 - sx1, sy2 - sy1)
                gc_mask = make_grabcut_mask(ext, rect)
                if gc_mask is not None:
                    alpha = cv2.resize(gc_mask, (tw, th), interpolation=cv2.INTER_LINEAR)
                else:
                    local_gc_fallbacks += 1
            if alpha is None:
                alpha = make_superellipse_mask(th, tw)

            resized_crop = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
            px1, py1, px2, py2 = placed
            blend_patch(
                canvas, resized_crop, alpha, px1, py1,
                modality=mod, local_luma_align=bool(local_luma_align),
            )
            placed_boxes.append(placed)

            ncx = ((px1 + px2) / 2.0) / cw
            ncy = ((py1 + py2) / 2.0) / ch
            nbw = (px2 - px1) / cw
            nbh = (py2 - py1) / ch
            if not (0.0 < ncx < 1.0 and 0.0 < ncy < 1.0 and 0.0 < nbw <= 1.0 and 0.0 < nbh <= 1.0):
                continue
            cid = int(item["class_id"])
            label_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}")
            inst_meta.append({
                "class_id": cid,
                "source_key": item["source_key"],
                "source_box_index": item["box_index"],
                "xyxy": [px1, py1, px2, py2],
                "scale_multiplier": round(scale_mul, 4),
            })

        if not label_lines:
            return None

        stem = f"cp_{task_idx:06d}"
        img_out = images_dir / f"{stem}.jpg"
        lbl_out = labels_dir / f"{stem}.txt"
        ok = cv2.imwrite(str(img_out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise RuntimeError(f"Failed writing synthetic image: {img_out}")
        lbl_out.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        cids_in_img = sorted({m["class_id"] for m in inst_meta})
        row = {
            "key": stem,
            "split": "train",
            "origin": "rare_copypaste",
            "modality": mod,
            "background_key": bg_entry["key"],
            "background_modality": bg_entry["modality"],
            "image": str(img_out.relative_to(out_root)),
            "image_sha256": checksum(img_out),
            "label": str(lbl_out.relative_to(out_root)),
            "label_sha256": checksum(lbl_out),
            "class_ids": cids_in_img,
            "instances": inst_meta,
        }
        return row, mod, used_fallback_mod, local_gc_fallbacks

    manifest_rows = []
    class_added = Counter()
    modality_stats = Counter()
    modality_fallbacks = 0
    grabcut_fallbacks = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        for res in pool.map(_composite_task, planned_tasks):
            if res is None:
                continue
            row, mod, used_fallback_mod, local_gc_fallbacks = res
            for cid in row["class_ids"]:
                class_added[cid] += 1
            modality_stats[mod] += 1
            if used_fallback_mod:
                modality_fallbacks += 1
            grabcut_fallbacks += local_gc_fallbacks
            manifest_rows.append(row)

    manifest_path = out_root / "copypaste-manifest.jsonl.gz"
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp_manifest, "wt", encoding="utf-8") as stream:
        for row in manifest_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)

    receipt = {
        "status": "complete",
        "kind": "rare_copypaste",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_receipt": str(receipt_path),
        "dataset_receipt_sha256": dataset_receipt_sha,
        "manifest": manifest_path.name,
        "manifest_sha256": checksum(manifest_path),
        "params": {
            "max_class_images": int(max_class_images),
            "target_per_class": int(target_per_class),
            "attr_max_class_images": int(attr_max_class_images),
            "attr_target_per_class": int(attr_target_per_class),
            "local_luma_align": bool(local_luma_align),
            "max_per_source": int(max_per_source),
            "max_images": int(max_images),
            "min_box_px": int(min_box_px),
            "max_box_area_ratio": float(max_box_area_ratio),
            "scale_range": [float(scale_range[0]), float(scale_range[1])],
            "watermark_margin": float(watermark_margin),
            "objects_per_image": [min_obj, max_obj],
            "mask_mode": mask_mode,
            "output_imgsz": int(output_imgsz),
            "chroma_threshold": float(chroma_threshold),
            "seed": int(seed),
        },
        "rare_classes_eligible": len(rare_classes),
        "rare_classes_augmented": len(class_added),
        "attr_scarce_classes_eligible": len(attr_scarce_classes),
        "attr_scarce_classes_augmented": sum(1 for cid in class_added if cid in attr_scarce_classes),
        "rare_classes_skipped": len(skipped_classes),
        "background_pools": {k: len(v) for k, v in bg_pools.items()},
        "generated_images": len(manifest_rows),
        "generated_instances": sum(len(r["instances"]) for r in manifest_rows),
        "modality_images": dict(modality_stats),
        "modality_fallbacks": modality_fallbacks,
        "grabcut_fallbacks": grabcut_fallbacks,
        "per_class_added_images": {str(k): int(v) for k, v in sorted(class_added.items())},
    }
    receipt_out = out_root / "copypaste-receipt.json"
    write_json(receipt_out, receipt)
    return receipt_out, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True, help="Frozen dataset directory containing receipt.json")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the frozen dataset")
    parser.add_argument("--max-class-images", type=int, default=50, help="Augment train classes with < N images")
    parser.add_argument("--target-per-class", type=int, default=30, help="Target total instances per rare class")
    parser.add_argument("--attr-max-class-images", type=int, default=0,
                        help="Also augment scarce attribute classes (subadult/juv/male/female) with < N train images")
    parser.add_argument("--attr-target-per-class", type=int, default=0,
                        help="Target total instances per scarce attribute class")
    parser.add_argument("--local-luma-align", action="store_true",
                        help="Enable mask-aware local luminance & IR contrast alignment during blending")
    parser.add_argument("--max-per-source", type=int, default=12, help="Max synthetic pastes per source box")
    parser.add_argument("--max-images", type=int, default=20000, help="Global cap on generated synthetic images")
    parser.add_argument("--min-box-px", type=int, default=24, help="Minimum source box short edge in pixels")
    parser.add_argument("--max-box-area-ratio", type=float, default=0.65, help="Max source box area fraction")
    parser.add_argument("--watermark-margin", type=float, default=0.08, help="Top/bottom margin avoiding camera watermarks")
    parser.add_argument("--mask-mode", choices=("ellipse_feather", "grabcut"), default="ellipse_feather")
    parser.add_argument("--output-imgsz", type=int, default=TRAIN_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None, help="Thread count for parallel JPEG decode/composite")
    args = parser.parse_args()
    os.umask(0o077)
    receipt_out, receipt = generate_rare_copypaste(
        args.frozen, args.out,
        max_class_images=args.max_class_images,
        target_per_class=args.target_per_class,
        attr_max_class_images=args.attr_max_class_images,
        attr_target_per_class=args.attr_target_per_class,
        local_luma_align=args.local_luma_align,
        max_per_source=args.max_per_source,
        max_images=args.max_images,
        min_box_px=args.min_box_px,
        max_box_area_ratio=args.max_box_area_ratio,
        watermark_margin=args.watermark_margin,
        mask_mode=args.mask_mode,
        output_imgsz=args.output_imgsz,
        seed=args.seed,
        workers=args.workers,
    )
    print(
        f"{checksum(receipt_out)}  {receipt_out} "
        f"(generated={receipt['generated_images']} imgs, {receipt['generated_instances']} objs, "
        f"classes={receipt['rare_classes_augmented']}, modalities={receipt['modality_images']})"
    )


if __name__ == "__main__":
    main()
