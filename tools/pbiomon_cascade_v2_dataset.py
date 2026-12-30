#!/usr/bin/env python3
"""Dataset builder for Cascade v2 (Empty / Person / Animal two-stage pipeline).

Builds a zero-copy 2-class Stage-1 YOLO dataset (`0: animal`, `1: person`, empty `.txt` = empty)
with strict anti-leakage deduplication across all train/test splits, plus 3-domain eval lists.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
from typing import Any

from pbiomon_crop_utils import read_jsonl_gz
from pbiomon_human_autolabel import (
    BUCKET_A,
    BUCKET_B,
    IMAGE_EXTENSIONS,
    write_yolo_labels,
)


def _load_frozen_human_class_ids(frozen_dir: Path) -> set[int]:
    classes_path = frozen_dir / "classes.json"
    if not classes_path.is_file():
        return set()
    data = json.loads(classes_path.read_text(encoding="utf-8"))
    items = data.get("classes", data) if isinstance(data, dict) else data
    human_ids: set[int] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        sp = str(item.get("species", "") or item.get("name", "")).strip()
        if sp == "人类":
            cid = item.get("id", item.get("class_id"))
            if cid is not None:
                human_ids.add(int(cid))
    return human_ids


def _remap_single_label(args: tuple[Path, Path, set[int]]) -> tuple[int, int, int]:
    """Convert one frozen label file into 2-class Stage-1 label (`0: animal`, `1: person`).

    Returns ``(is_empty, n_animal_boxes, n_person_boxes)``.
    """
    src_lbl, dst_lbl, human_ids = args
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    if not src_lbl.is_file():
        dst_lbl.write_text("", encoding="utf-8")
        return (1, 0, 0)

    raw = src_lbl.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    n_animal = 0
    n_person = 0
    for line in raw:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        new_cid = 1 if cid in human_ids else 0
        if new_cid == 1:
            n_person += 1
        else:
            n_animal += 1
        out_lines.append(f"{new_cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")

    if out_lines:
        dst_lbl.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        return (0, n_animal, n_person)
    dst_lbl.write_text("", encoding="utf-8")
    return (1, 0, 0)


def _resolve_frozen_rel_lines(list_path: Path, frozen_dir: Path) -> list[str]:
    """Return image paths relative to `frozen_dir` (e.g. `images/train/xxx.jpg`)."""
    rels: list[str] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        p = Path(s)
        if p.is_absolute():
            try:
                rel = str(p.relative_to(frozen_dir))
            except ValueError:
                rel = s
        else:
            rel = s
        rels.append(rel)
    return rels


def _mirror_frozen_split(
    rel_paths: list[str],
    frozen_dir: Path,
    mirror_root: Path,
    human_ids: set[int],
    workers: int = 16,
) -> dict[str, Any]:
    """Create 2-class `.txt` labels in `mirror_root/labels/...` and return mapped image paths."""
    tasks: list[tuple[Path, Path, set[int]]] = []
    mapped_imgs: list[str] = []
    empty_imgs: list[str] = []

    for rel in rel_paths:
        # Expect rel like "images/train/foo.jpg" or "images/test/foo.jpg"
        rel_p = Path(rel)
        parts = list(rel_p.parts)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            lbl_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
            lbl_rel = Path(*lbl_parts).with_suffix(".txt")
        else:
            lbl_rel = Path("labels") / rel_p.with_suffix(".txt")

        src_lbl = frozen_dir / lbl_rel
        dst_lbl = mirror_root / lbl_rel
        dst_img = mirror_root / rel_p
        mapped_imgs.append(str(dst_img))
        tasks.append((src_lbl, dst_lbl, human_ids))

    # Pre-create unique parent label dirs once to avoid contention
    for parent in {dst.parent for _, dst, _ in tasks}:
        parent.mkdir(parents=True, exist_ok=True)

    n_empty = 0
    n_animal_boxes = 0
    n_person_boxes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for img_str, (is_emp, na, np_b) in zip(mapped_imgs, ex.map(_remap_single_label, tasks)):
            n_empty += is_emp
            n_animal_boxes += na
            n_person_boxes += np_b
            if is_emp:
                empty_imgs.append(img_str)

    return {
        "mapped_images": mapped_imgs,
        "empty_images": empty_imgs,
        "count": len(mapped_imgs),
        "empty_count": n_empty,
        "animal_boxes": n_animal_boxes,
        "person_boxes": n_person_boxes,
    }


def _ensure_empty_labels_for_dir(images_dir: Path, labels_dir: Path) -> list[Path]:
    labels_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    for p in imgs:
        lbl = labels_dir / f"{p.stem}.txt"
        if not lbl.exists():
            lbl.write_text("", encoding="utf-8")
    return imgs


def build_stage1_dataset(args: argparse.Namespace) -> None:
    frozen_dir = Path(args.frozen).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    mirror_root = out_dir / "frozen_2cls"
    mirror_root.mkdir(parents=True, exist_ok=True)
    mirror_images = mirror_root / "images"
    if not mirror_images.exists() and not mirror_images.is_symlink():
        os.symlink(frozen_dir / "images", mirror_images)

    human_ids = _load_frozen_human_class_ids(frozen_dir)
    print(f"[stage1-build] Detected frozen human class IDs: {sorted(human_ids)}", flush=True)

    # 1. Read frozen splits
    frozen_train_rels = _resolve_frozen_rel_lines(frozen_dir / "train.txt", frozen_dir)
    frozen_archive_rels = _resolve_frozen_rel_lines(frozen_dir / "test-archive.txt", frozen_dir)
    frozen_legacy_rels = (
        _resolve_frozen_rel_lines(frozen_dir / "test-legacy.txt", frozen_dir)
        if (frozen_dir / "test-legacy.txt").is_file()
        else []
    )

    # Collect all test stems for strict anti-leakage auditing
    test_stems: set[str] = set()
    for rel in frozen_archive_rels + frozen_legacy_rels:
        test_stems.add(Path(rel).stem)

    human_test_imgs: list[Path] = []
    if args.human_test_dir:
        human_test_dir = Path(args.human_test_dir).resolve()
        human_test_imgs = sorted(
            p for p in human_test_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for p in human_test_imgs:
            test_stems.add(p.stem)

    empty_test_imgs: list[Path] = []
    if args.empty_test_dir:
        empty_test_dir = Path(args.empty_test_dir).resolve()
        empty_test_labels_dir = empty_test_dir.parent / "labels"
        empty_test_imgs = _ensure_empty_labels_for_dir(empty_test_dir, empty_test_labels_dir)
        for p in empty_test_imgs:
            test_stems.add(p.stem)

    # 2. Mirror frozen labels into 2-class labels
    print("[stage1-build] Remapping frozen train/archive/legacy labels to 2-class...", flush=True)
    train_mirror = _mirror_frozen_split(frozen_train_rels, frozen_dir, mirror_root, human_ids, workers=args.workers)
    archive_mirror = _mirror_frozen_split(frozen_archive_rels, frozen_dir, mirror_root, human_ids, workers=args.workers)
    legacy_mirror = (
        _mirror_frozen_split(frozen_legacy_rels, frozen_dir, mirror_root, human_ids, workers=args.workers)
        if frozen_legacy_rels
        else {"mapped_images": [], "empty_images": [], "count": 0, "empty_count": 0, "animal_boxes": 0, "person_boxes": 0}
    )

    # 3. Process human_action train auto-labeled records
    human_train_accepted: list[str] = []
    human_train_leaked = 0
    human_bucket_counts = {"A": 0, "B": 0}
    if args.human_autolabel_records:
        records = read_jsonl_gz(Path(args.human_autolabel_records))
        # Write labels directly beside images (images/ -> labels/)
        if records:
            sample_img = Path(records[0]["image"])
            labels_dir = sample_img.parent.parent / "labels"
            write_yolo_labels(records, labels_dir, include_bucket_b=bool(args.include_bucket_b))
        for rec in records:
            bucket = rec["bucket"]
            if bucket != BUCKET_A and not (args.include_bucket_b and bucket == BUCKET_B):
                continue
            p = Path(rec["image"]).resolve()
            if p.stem in test_stems:
                human_train_leaked += 1
                continue
            human_train_accepted.append(str(p))
            if bucket == BUCKET_A:
                human_bucket_counts["A"] += 1
            else:
                human_bucket_counts["B"] += 1

    # 4. Process human_action test auto-labeled records (for per-epoch val_combined person AP monitoring)
    human_val_labeled: list[str] = []
    if args.human_test_autolabel_records:
        t_records = read_jsonl_gz(Path(args.human_test_autolabel_records))
        if t_records:
            sample_img = Path(t_records[0]["image"])
            t_labels_dir = sample_img.parent.parent / "labels"
            write_yolo_labels(t_records, t_labels_dir, include_bucket_b=bool(args.include_bucket_b))
        for rec in t_records:
            if rec["bucket"] == BUCKET_A or (args.include_bucket_b and rec["bucket"] == BUCKET_B):
                human_val_labeled.append(str(Path(rec["image"]).resolve()))

    # 5. Process extra empty (no_target) train photos
    empty_train_accepted: list[str] = []
    empty_train_leaked = 0
    if args.empty_train_dir:
        empty_train_dir = Path(args.empty_train_dir).resolve()
        empty_train_labels_dir = empty_train_dir.parent / "labels"
        all_empty_train = _ensure_empty_labels_for_dir(empty_train_dir, empty_train_labels_dir)
        for p in all_empty_train:
            if p.stem in test_stems:
                empty_train_leaked += 1
                continue
            empty_train_accepted.append(str(p.resolve()))

    # 6. Assemble train.txt (with deterministic shuffle and human_repeat oversampling)
    rng = random.Random(int(args.seed))
    train_lines: list[str] = []
    train_lines.extend(train_mirror["mapped_images"])
    train_lines.extend(empty_train_accepted)
    for _ in range(max(1, int(args.human_repeat))):
        train_lines.extend(human_train_accepted)
    rng.shuffle(train_lines)

    train_txt = out_dir / "train.txt"
    train_txt.write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    # 7. Assemble 3-domain eval lists + combined per-epoch validation list
    val_archive_txt = out_dir / "val_archive_2cls.txt"
    val_archive_txt.write_text("\n".join(archive_mirror["mapped_images"]) + "\n", encoding="utf-8")

    val_empty_lines = [str(p.resolve()) for p in empty_test_imgs] + legacy_mirror["empty_images"]
    val_empty_txt = out_dir / "val_empty.txt"
    val_empty_txt.write_text("\n".join(val_empty_lines) + "\n", encoding="utf-8")

    val_human_all_txt = out_dir / "val_human_all.txt"
    val_human_all_txt.write_text("\n".join(str(p.resolve()) for p in human_test_imgs) + "\n", encoding="utf-8")

    val_human_labeled_txt = out_dir / "val_human_labeled.txt"
    val_human_labeled_txt.write_text("\n".join(human_val_labeled) + "\n", encoding="utf-8")

    # Fast balanced per-epoch validation set (all 20,245 archive + up to 2,000 empty + up to 2,000 labeled human)
    val_empty_sub = rng.sample(val_empty_lines, min(2000, len(val_empty_lines))) if val_empty_lines else []
    val_human_sub = rng.sample(human_val_labeled, min(2000, len(human_val_labeled))) if human_val_labeled else []
    val_combined = archive_mirror["mapped_images"] + val_empty_sub + val_human_sub
    val_combined_txt = out_dir / "val_combined.txt"
    val_combined_txt.write_text("\n".join(val_combined) + "\n", encoding="utf-8")

    # 8. Write Ultralytics dataset YAML
    yaml_text = (
        f"path: {out_dir}\n"
        f"train: {train_txt}\n"
        f"val: {val_combined_txt}\n"
        f"nc: 2\n"
        f"names:\n"
        f"  0: animal\n"
        f"  1: person\n"
    )
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")

    total_train_entries = len(train_lines)
    total_empty_train = train_mirror["empty_count"] + len(empty_train_accepted)
    total_human_entries = len(human_train_accepted) * max(1, int(args.human_repeat))
    stats = {
        "out_dir": str(out_dir),
        "dataset_yaml": str(yaml_path),
        "frozen_human_class_ids": sorted(human_ids),
        "train": {
            "total_entries": total_train_entries,
            "frozen_total": train_mirror["count"],
            "frozen_empty": train_mirror["empty_count"],
            "frozen_animal_boxes": train_mirror["animal_boxes"],
            "frozen_person_boxes": train_mirror["person_boxes"],
            "extra_empty_added": len(empty_train_accepted),
            "extra_empty_leaked_skipped": empty_train_leaked,
            "human_unique_accepted": len(human_train_accepted),
            "human_bucket_counts": human_bucket_counts,
            "human_repeat": max(1, int(args.human_repeat)),
            "human_effective_entries": total_human_entries,
            "human_leaked_skipped": human_train_leaked,
            "effective_empty_pct": round(100.0 * total_empty_train / max(total_train_entries, 1), 2),
            "effective_person_pct": round(100.0 * total_human_entries / max(total_train_entries, 1), 2),
        },
        "eval": {
            "val_archive_2cls": archive_mirror["count"],
            "val_empty_total": len(val_empty_lines),
            "val_empty_no_target": len(empty_test_imgs),
            "val_empty_legacy": len(legacy_mirror["empty_images"]),
            "val_human_all": len(human_test_imgs),
            "val_human_labeled": len(human_val_labeled),
            "val_combined": len(val_combined),
        },
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def prebuild_ultralytics_caches(
    frozen_dir: Path,
    stage1_dir: Path,
    *,
    human_records_paths: list[Path] | None = None,
    workers: int = 32,
) -> dict[str, str]:
    """Fast pre-builder for Ultralytics `.cache` files (reuses frozen caches + header-only PIL reads).

    Turns a ~2.5-hour full-JPEG scan into ~25 seconds and prevents DDP barrier timeouts on 8xT4.
    """
    import numpy as np
    from PIL import Image
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import get_hash, img2label_paths, save_dataset_cache_file

    human_ids = _load_frozen_human_class_ids(frozen_dir)
    mirror_root = (stage1_dir / "frozen_2cls").resolve()
    frozen_resolved = frozen_dir.resolve()

    # 1. Load existing frozen train.cache & test.cache into a fast im_file -> (shape, cls, bboxes) lookup
    frozen_lookup: dict[str, tuple[tuple[int, int], np.ndarray, np.ndarray]] = {}
    cache_version = "1.0.13"
    for cname in ("train.cache", "test.cache"):
        cpath = frozen_resolved / "labels" / cname
        if not cpath.is_file():
            continue
        cdata = np.load(cpath, allow_pickle=True).item()
        cache_version = str(cdata.get("version", cache_version))
        for lb in cdata.get("labels", []):
            src_im = Path(lb["im_file"])
            try:
                rel = src_im.relative_to(frozen_resolved)
            except ValueError:
                continue
            mapped_im = str(mirror_root / rel)
            cls_arr = np.asarray(lb["cls"], dtype=np.float32)
            if len(cls_arr) > 0:
                new_cls = np.isin(cls_arr.astype(np.int64), list(human_ids)).astype(np.float32)
                bboxes = np.asarray(lb["bboxes"], dtype=np.float32)
            else:
                new_cls = np.zeros((0, 1), dtype=np.float32)
                bboxes = np.zeros((0, 4), dtype=np.float32)
            frozen_lookup[mapped_im] = (tuple(lb["shape"]), new_cls, bboxes)

    # 2. Load known (h, w) shapes for human_action images from autolabel records
    known_shapes: dict[str, tuple[int, int]] = {}
    for rec_p in human_records_paths or []:
        if rec_p.is_file():
            for rec in read_jsonl_gz(rec_p):
                known_shapes[str(Path(rec["image"]).resolve())] = (int(rec["h"]), int(rec["w"]))

    def _read_shape_and_label(pair: tuple[str, str]) -> dict[str, Any] | None:
        im_str, lbl_str = pair
        hit = frozen_lookup.get(im_str)
        if hit is not None:
            shape, cls_arr, bboxes = hit
            return {
                "im_file": im_str,
                "shape": shape,
                "cls": cls_arr,
                "bboxes": bboxes,
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
            }
        shape = known_shapes.get(im_str)
        if shape is None:
            try:
                with Image.open(im_str) as im:
                    w, h = im.size
                    # Apply EXIF transpose orientation check matching Ultralytics exif_size
                    exif = im.getexif()
                    orient = exif.get(274, 1) if exif else 1
                    if orient in (6, 8):
                        w, h = h, w
                shape = (int(h), int(w))
            except Exception:
                return None

        lbl_p = Path(lbl_str)
        cls_list: list[list[float]] = []
        box_list: list[list[float]] = []
        if lbl_p.is_file():
            raw = lbl_p.read_text(encoding="utf-8").splitlines()
            for line in raw:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_list.append([float(parts[0])])
                    box_list.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        if cls_list:
            cls_arr = np.asarray(cls_list, dtype=np.float32)
            bboxes = np.asarray(box_list, dtype=np.float32)
        else:
            cls_arr = np.zeros((0, 1), dtype=np.float32)
            bboxes = np.zeros((0, 4), dtype=np.float32)
        return {
            "im_file": im_str,
            "shape": shape,
            "cls": cls_arr,
            "bboxes": bboxes,
            "segments": [],
            "keypoints": None,
            "normalized": True,
            "bbox_format": "xywh",
        }

    created: dict[str, str] = {}
    for split_name, txt_name in (("train", "train.txt"), ("val", "val_combined.txt")):
        txt_path = stage1_dir / txt_name
        if not txt_path.is_file():
            continue
        # Match Ultralytics BaseDataset.get_img_files exact file ordering (sorted!)
        raw_lines = [s.strip() for s in txt_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        im_files = sorted(raw_lines)
        label_files = img2label_paths(im_files)
        cache_path = Path(label_files[0]).parent.with_suffix(".cache")
        scan_args = (False, 2, None, False)
        cache_hash = get_hash(label_files + im_files + [str(scan_args)])

        labels: list[dict[str, Any]] = []
        n_empty = 0
        n_corrupt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_read_shape_and_label, zip(im_files, label_files)):
                if item is None:
                    n_corrupt += 1
                    continue
                if len(item["cls"]) == 0:
                    n_empty += 1
                labels.append(item)

        n_total = len(im_files)
        n_found = len(labels)
        cache_dict = {
            "labels": labels,
            "hash": cache_hash,
            "results": (n_found, 0, n_empty, n_corrupt, n_total),
            "msgs": [],
        }
        save_dataset_cache_file(f"{split_name}: ", cache_path, cache_dict, cache_version)
        created[split_name] = str(cache_path)
        print(
            f"[prebuild-cache {split_name}] path={cache_path} total={n_total} found={n_found} "
            f"empty={n_empty} corrupt={n_corrupt}",
            flush=True,
        )
    return created


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 2-class Stage-1 YOLO dataset for Cascade v2.")
    p.add_argument("--frozen", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--human-autolabel-records", default="")
    p.add_argument("--human-test-dir", default="")
    p.add_argument("--human-test-autolabel-records", default="")
    p.add_argument("--empty-train-dir", default="")
    p.add_argument("--empty-test-dir", default="")
    p.add_argument("--human-repeat", type=int, default=2)
    p.add_argument("--include-bucket-b", action="store_true", default=True)
    p.add_argument("--no-include-bucket-b", dest="include_bucket_b", action="store_false")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prebuild-cache-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    _args = parse_args()
    if _args.prebuild_cache_only:
        rec_paths = [
            Path(p) for p in (_args.human_autolabel_records, _args.human_test_autolabel_records) if p
        ]
        prebuild_ultralytics_caches(
            Path(_args.frozen),
            Path(_args.out_dir),
            human_records_paths=rec_paths,
            workers=max(16, int(_args.workers)),
        )
    else:
        build_stage1_dataset(_args)
