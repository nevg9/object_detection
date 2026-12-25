#!/usr/bin/env python3
"""Repack an existing frozen Pbiomon dataset with Species 2000 canonical taxonomy and anti-inversion split."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from pbiomon_classes import load_registry
from pbiomon_legacy_partitions import emit, records
from pbiomon_small_class_split import DEFAULT_MAX_TEST_RATIO, Group, choose_test_groups
from pbiomon_species_canonical import (
    DEFAULT_CANONICAL_CONFIG,
    build_canonical_registry,
    load_canonical_rules,
)
from pbiomon_train import check_file, checksum, local_child, write_json


class _ConnectedGroups:
    def __init__(self):
        self.parents = {}
        self.owners = {}

    def root(self, node):
        while node != self.parents[node]:
            self.parents[node] = self.parents[self.parents[node]]
            node = self.parents[node]
        return node

    def add(self, node, identities):
        self.parents.setdefault(node, node)
        for ident in identities:
            prev = self.owners.setdefault(ident, node)
            if prev != node:
                self.parents[self.root(node)] = self.root(prev)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _parse_yolo_label(path: Path):
    rows = []
    raw = path.read_text(encoding="ascii")
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed YOLO label line in {path}: {line!r}")
        rows.append((int(parts[0]), parts[1], parts[2], parts[3], parts[4]))
    return rows


def repack_dataset(args, stage: Path):
    source_root = args.source_frozen.resolve()
    source_receipt_path = source_root / "receipt.json"
    source_receipt = json.loads(source_receipt_path.read_bytes())
    if source_receipt.get("status") != "frozen":
        raise ValueError(f"Source dataset is not frozen: {source_receipt_path}")

    source_manifest_path = check_file(
        local_child(source_root, "manifest.jsonl.gz"),
        source_receipt["files"]["manifest.jsonl.gz"],
    )
    source_classes_path = check_file(
        local_child(source_root, "classes.json"),
        source_receipt["files"]["classes.json"],
    )
    source_classes, _, _ = load_registry(source_classes_path)
    legacy_registry, _, _ = load_registry(args.legacy_registry.resolve())
    rules = load_canonical_rules(args.canonical_config)

    legacy_regression_shas = set()
    if args.legacy_regression is not None:
        for row in records(args.legacy_regression, compressed=args.legacy_regression.suffix == ".gz"):
            legacy_regression_shas.add(row["sha256"])

    # Pass 1: Read all manifest rows & labels, apply canonical species resolution,
    # and collect observed canonical classes + legacy per-class counts.
    samples = []
    excluded_rows = []
    observed_keys = set()
    legacy_old_id_counts = Counter()
    species_ids_by_canonical = defaultdict(set)
    remap_stats = Counter()

    for row in records(source_manifest_path):
        old_split = row["split"]
        origin = row["origin"]
        old_image_rel = row["image"].lstrip("./")
        old_label_rel = row["label"].lstrip("./")
        old_image_path = local_child(source_root, old_image_rel)
        old_label_path = local_child(source_root, old_label_rel)
        if not old_image_path.is_file() or not old_label_path.is_file():
            raise ValueError(f"Missing media or label in source frozen dataset: {row['key']}")

        label_rows = _parse_yolo_label(old_label_path)
        source_name = row.get("source_media") or row.get("key")

        # Preserve verified empty background images as-is.
        if not label_rows:
            samples.append({
                "row": row,
                "image_path": old_image_path,
                "boxes": [],
                "class_keys": set(),
            })
            remap_stats[f"kept_background:{origin}"] += 1
            continue

        remapped_boxes = []
        had_excluded = False
        for old_cid, x, y, w, h in label_rows:
            if origin == "legacy":
                legacy_old_id_counts[old_cid] += 1
            src_cls = source_classes[old_cid]
            canon_key, reason = rules.resolve_class_tuple(
                src_cls["species"], src_cls["gender"], src_cls["age"], source_name=source_name,
            )
            remap_stats[f"box:{reason}"] += 1
            if canon_key is None:
                had_excluded = True
                continue
            observed_keys.add(canon_key)
            remapped_boxes.append((canon_key, x, y, w, h))
            if src_cls.get("species_ids"):
                species_ids_by_canonical[canon_key[0]].update(src_cls["species_ids"])

        if not remapped_boxes:
            excluded_rows.append({
                "origin": origin,
                "key": row["key"],
                "reason": "excluded_non_target_species",
                "previous_class_ids": row.get("class_ids", []),
            })
            remap_stats[f"excluded_sample:{origin}"] += 1
            continue

        if had_excluded:
            remap_stats[f"partial_excluded_box_sample:{origin}"] += 1

        samples.append({
            "row": row,
            "image_path": old_image_path,
            "boxes": remapped_boxes,
            "class_keys": {box[0] for box in remapped_boxes},
        })

    # Pass 2: Build compact canonical class registry with Strategy-A legacy weight mapping.
    canonical_entries, key_to_id = build_canonical_registry(
        observed_keys,
        legacy_registry,
        rules,
        legacy_class_image_counts=legacy_old_id_counts,
        species_ids_by_species=species_ids_by_canonical,
    )

    # Pass 3: Reconstruct anti-leakage connected capture groups and run anti-inversion 90/10 split.
    graph = _ConnectedGroups()
    group_counts = defaultdict(Counter)
    group_classes = defaultdict(Counter)
    locked = set()
    sample_nodes = []
    origin_totals = Counter()

    for sample in samples:
        row = sample["row"]
        origin = row["origin"]
        origin_totals[origin] += 1
        node = ("legacy", row["group_id"]) if origin == "legacy" else ("archive", row["group_id"])
        sample_nodes.append(node)
        idents = [("original", row["original_sha256"])]
        if row.get("reference_jpeg_sha256"):
            idents.append(("reference_jpeg", row["reference_jpeg_sha256"]))
        if row.get("capture_link_group"):
            idents.append(("capture_link", row["capture_link_group"]))
        if row.get("displayed_rgb_sha256"):
            idents.append(("displayed_photo", row["displayed_rgb_sha256"]))
        graph.add(node, idents)
        group_counts[node][origin] += 1
        group_classes[node].update(sample["class_keys"])
        if origin == "legacy" and row["original_sha256"] in legacy_regression_shas:
            locked.add(node)

    merged_counts = defaultdict(Counter)
    merged_classes = defaultdict(Counter)
    for node in group_counts:
        root = graph.root(node)
        merged_counts[root].update(group_counts[node])
        merged_classes[root].update(group_classes[node])

    blocked = {graph.root(node) for node in locked}
    # Groups spanning legacy and archive stay in train to prevent any cross-library leakage.
    blocked.update(
        root for root, cnt in merged_counts.items()
        if "legacy" in cnt and ("archive_photo" in cnt or "archive_video" in cnt)
    )

    cohorts = {}
    for root, cnt in merged_counts.items():
        if root in blocked:
            continue
        if "legacy" in cnt:
            cohorts[root] = "legacy"
        elif cnt["archive_video"] >= cnt["archive_photo"]:
            cohorts[root] = "archive_video"
        else:
            cohorts[root] = "archive_photo"

    groups = {root: Group(sum(cnt.values()), merged_classes[root]) for root, cnt in merged_counts.items()}
    total_images = sum(g.images for g in groups.values())
    budget = total_images // 10
    legacy_budget = origin_totals["legacy"] // 10
    video_budget = origin_totals["archive_video"] // 10
    photo_budget = max(0, budget - legacy_budget - video_budget)
    budgets = {"legacy": legacy_budget, "archive_photo": photo_budget, "archive_video": video_budget}
    present_cohorts = set(cohorts.values())
    if not (present_cohorts >= {"archive_photo", "archive_video"}):
        cohorts = {root: ("legacy" if c == "legacy" else "archive") for root, c in cohorts.items()}
        budgets = {"legacy": legacy_budget, "archive": max(0, budget - legacy_budget)}

    selected, split_report = choose_test_groups(
        groups,
        {},
        0,
        blocked,
        cohorts=cohorts,
        cohort_budgets=budgets,
        max_test_ratio=args.max_test_ratio,
    )

    # Pass 4: Materialize new frozen dataset with instant hardlinks and remapped YOLO labels.
    for split in ("train", "test"):
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)

    counters = defaultdict(Counter)
    lists = defaultdict(list)
    test_webp_count = 0
    same_dev = source_root.stat().st_dev == stage.stat().st_dev

    with (
        gzip.open(stage / "manifest.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as manifest_out,
        gzip.open(stage / "excluded.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as excluded_out,
    ):
        for ex in excluded_rows:
            emit(excluded_out, ex)

        for sample, node in zip(samples, sample_nodes):
            row = sample["row"]
            origin = row["origin"]
            root = graph.root(node)
            new_split = "test" if root in selected else "train"
            key = row["key"]
            src_img = sample["image_path"]
            suffix = src_img.suffix
            dst_img = stage / "images" / new_split / (key + suffix)
            dst_lbl = stage / "labels" / new_split / (key + ".txt")

            if same_dev:
                os.link(src_img, dst_img, follow_symlinks=False)
            else:
                shutil.copyfile(src_img, dst_img)
                dst_img.chmod(0o400)

            dedup_lines = sorted({
                (key_to_id[canon_key], x, y, w, h)
                for canon_key, x, y, w, h in sample["boxes"]
            })
            label_text = "".join(f"{cid} {x} {y} {w} {h}\n" for cid, x, y, w, h in dedup_lines)
            dst_lbl.write_text(label_text, encoding="ascii")
            dst_lbl.chmod(0o400)
            label_sha = _sha256_text(label_text)

            class_ids = sorted({cid for cid, *_ in dedup_lines})
            rel_img = "./" + str(dst_img.relative_to(stage))
            rel_lbl = str(dst_lbl.relative_to(stage))

            lists[new_split].append(rel_img)
            if new_split == "test":
                cohort_key = "test-legacy" if origin == "legacy" else "test-archive"
                lists[cohort_key].append(rel_img)
                if suffix == ".webp":
                    test_webp_count += 1
            counters[new_split][origin] += 1
            if new_split == "train" and suffix == ".webp":
                counters["prepared_archive_training"][origin] += 1
            counters[f"{new_split}_class_boxes"].update(cid for cid, *_ in dedup_lines)
            counters[f"{new_split}_class_images"].update(class_ids)

            out_row = {
                **row,
                "split": new_split,
                "image": rel_img,
                "label": rel_lbl,
                "label_sha256": label_sha,
                "class_ids": class_ids,
                "taxonomy_parents": sorted({canonical_entries[cid]["taxonomy_parent"] for cid in class_ids}),
            }
            if new_split == "test" and not out_row.get("exposure_evidence"):
                out_row["exposure_evidence"] = (
                    "Retrospectively held out from historical training inputs"
                    if origin == "legacy"
                    else "Verified independent archive capture group with no exact or filename match to historical train."
                )
            elif new_split == "train":
                out_row["exposure_evidence"] = None

            # Update reviewed_frame boxes species/gender/age if present so manifest metadata stays consistent.
            if isinstance(out_row.get("reviewed_frame"), dict) and isinstance(out_row["reviewed_frame"].get("boxes"), list):
                new_frame_boxes = []
                for box in out_row["reviewed_frame"]["boxes"]:
                    canon_key, _ = rules.resolve_class_tuple(
                        box["species"], box.get("gender"), box.get("age"), source_name=row.get("source_media"),
                    )
                    if canon_key is None:
                        continue
                    new_box = dict(box)
                    if canon_key[0] != box["species"]:
                        new_box["raw_species"] = box["species"]
                    new_box["species"] = canon_key[0]
                    new_box["gender"] = canon_key[1]
                    new_box["age"] = canon_key[2]
                    new_box["taxonomy_parent"] = rules.parent_for(canon_key[0])
                    new_frame_boxes.append(new_box)
                out_row["reviewed_frame"] = {**out_row["reviewed_frame"], "boxes": new_frame_boxes}

            emit(manifest_out, out_row)

    # Enforce the exact small-class train/test invariant checked by freeze & train.
    train_classes, test_classes = counters["train_class_images"], counters["test_class_images"]
    if any(train_classes[code] == 0 or train_classes[code] + count <= 3 for code, count in test_classes.items()):
        raise ValueError("A test class has three or fewer distinct images or no remaining training image")
    if any(test_classes[code] > train_classes[code] for code in test_classes):
        raise ValueError("Anti-inversion violation: a class has more test images than train images")

    for split_name in ("train", "test", "test-archive", "test-legacy"):
        content = "\n".join(lists[split_name]) + ("\n" if lists[split_name] else "")
        (stage / f"{split_name}.txt").write_text(content, encoding="utf-8")

    write_json(stage / "classes.json", canonical_entries)
    write_json(stage / "class-counts.json", {
        split: {
            "images": {str(k): v for k, v in sorted(counters[f"{split}_class_images"].items())},
            "boxes": {str(k): v for k, v in sorted(counters[f"{split}_class_boxes"].items())},
        }
        for split in ("train", "test")
    })
    write_json(stage / "data.yaml", {
        "train": "train.txt",
        "val": "test.txt",
        "test": "test.txt",
        "names": [row["name"] for row in canonical_entries],
    })

    (stage / "metadata").mkdir(exist_ok=True)
    artifacts = [
        "data.yaml", "classes.json", "manifest.jsonl.gz", "excluded.jsonl.gz", "class-counts.json",
        "train.txt", "test.txt", "test-archive.txt", "test-legacy.txt",
    ]
    # Copy canonical config & split summary into metadata/
    canon_meta = stage / "metadata/species-canonical-config.json"
    shutil.copyfile(rules.config_path, canon_meta)
    artifacts.append("metadata/species-canonical-config.json")

    split_summary_meta = stage / "metadata/class-split-summary.json"
    write_json(split_summary_meta, [
        {
            "class": list(item["class"]),
            "total": item["total"],
            "test_target": item["test_target"],
            "test": item["test"],
            "train": item["train"],
        }
        for item in split_report["class_counts"]
    ])
    artifacts.append("metadata/class-split-summary.json")

    receipt = {
        "purpose": source_receipt.get("purpose", "comparison"),
        "status": "frozen",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "repacked_from": {
            "source_frozen": str(source_root),
            "source_receipt_sha256": checksum(source_receipt_path),
        },
        "canonical_taxonomy": {
            "version": rules.version,
            "config_sha256": checksum(canon_meta),
            "species_count": len({row["species"] for row in canonical_entries}),
            "taxonomy_parent_count": len({row["taxonomy_parent"] for row in canonical_entries}),
            "class_count": len(canonical_entries),
            "inherited_legacy_classes": sum(1 for row in canonical_entries if row["source_legacy_id"] is not None),
            "added_classes": sum(1 for row in canonical_entries if row["source_legacy_id"] is None),
            "remap_stats": dict(sorted(remap_stats.items())),
        },
        "inputs": {
            "source_receipt": checksum(source_receipt_path),
            "legacy_registry": checksum(args.legacy_registry.resolve()),
            "canonical_config": checksum(canon_meta),
        },
        "split_sizes": {split: len(lists[split]) for split in ("train", "test")},
        "train_box_policy": source_receipt.get("train_box_policy", {}),
        "train_sources": {k: counters["train"][k] for k in ("legacy", "archive_photo", "archive_video")},
        "split_sources": {
            split: {k: counters[split][k] for k in ("legacy", "archive_photo", "archive_video")}
            for split in ("train", "test")
        },
        "test_sources": {"legacy": len(lists["test-legacy"]), "archive": len(lists["test-archive"])},
        "test_webp_images": test_webp_count,
        "excluded_samples": len(excluded_rows),
        "split_policy": "small_class_train_test",
        "test_fraction_target": 0.1,
        "training_only_class_max_images": 3,
        "split_report": {k: v for k, v in split_report.items() if k != "class_counts"},
        "legacy_test_historical_training_exposure": source_receipt.get("legacy_test_historical_training_exposure", True),
        "files": {name: checksum(stage / name) for name in artifacts},
    }
    if counters["prepared_archive_training"] and "prepared_archive_training" in source_receipt:
        receipt["prepared_archive_training"] = {
            "sources": dict(counters["prepared_archive_training"]),
            "settings": source_receipt["prepared_archive_training"]["settings"],
        }
    write_json(stage / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-frozen", type=Path, required=True)
    parser.add_argument("--legacy-registry", type=Path, required=True)
    parser.add_argument("--canonical-config", type=Path, default=DEFAULT_CANONICAL_CONFIG)
    parser.add_argument("--legacy-regression", type=Path,
                        help="Optional legacy-regression-confirmed.jsonl to lock those samples in train")
    parser.add_argument("--max-test-ratio", type=float, default=DEFAULT_MAX_TEST_RATIO)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as tmp:
        stage = Path(tmp)
        receipt = repack_dataset(args, stage)
        stage.rename(args.out)
    print(f"{checksum(args.out / 'receipt.json')}  {args.out / 'receipt.json'}")
    print(json.dumps(receipt["canonical_taxonomy"], ensure_ascii=False, indent=2))
    print(json.dumps(receipt["split_sizes"], ensure_ascii=False, indent=2))
    print(json.dumps(receipt["split_report"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
