#!/usr/bin/env python3
"""Build a deterministic Repeat Factor Sampling (RFS) train manifest without modifying the frozen dataset."""

import argparse
from collections import Counter
import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
import random

from pbiomon_train import check_file, checksum, local_child, write_json


BUCKET_RANGES = (
    ("1-3", 1, 3),
    ("4-9", 4, 9),
    ("10-19", 10, 19),
    ("20-49", 20, 49),
    ("50-199", 50, 199),
    ("200-999", 200, 999),
    ("1k-10k", 1000, 10000),
    (">10k", 10001, None),
)


def compute_class_repeat_factors(train_class_counts, threshold, max_repeat):
    if threshold < 1:
        raise ValueError("threshold must be >= 1")
    if max_repeat < 1:
        raise ValueError("max_repeat must be >= 1")
    factors = {}
    for cid_str, count in train_class_counts.items():
        n = int(count)
        if n <= 0 or n >= threshold:
            factors[int(cid_str)] = 1
        else:
            raw = math.sqrt(float(threshold) / float(n))
            factors[int(cid_str)] = min(max_repeat, max(1, int(round(raw))))
    return factors


def load_verified_copypaste(receipt_path, expected_dataset_sha256):
    receipt_path = receipt_path.resolve()
    seal = json.loads(receipt_path.read_bytes())
    if seal.get("status") != "complete" or seal.get("kind") != "rare_copypaste":
        raise ValueError(f"Invalid copy-paste receipt: {receipt_path}")
    if seal.get("dataset_receipt_sha256") != expected_dataset_sha256:
        raise ValueError("Copy-paste package belongs to a different frozen dataset")
    manifest_file = local_child(receipt_path.parent, seal["manifest"])
    check_file(manifest_file, seal["manifest_sha256"])
    extra_rows = []
    with gzip.open(manifest_file, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            image = local_child(receipt_path.parent, row["image"])
            label = local_child(receipt_path.parent, row["label"])
            check_file(image, row["image_sha256"])
            check_file(label, row["label_sha256"])
            extra_rows.append({
                "image": str(image),
                "class_ids": [int(cid) for cid in row.get("class_ids", [])],
            })
    if len(extra_rows) != int(seal["generated_images"]):
        raise ValueError("Copy-paste manifest count disagrees with its receipt")
    return extra_rows, checksum(receipt_path), seal


def build_rfs_split(frozen_dir, out_dir, *, threshold=80, max_repeat=5, seed=0, copypaste_receipt=None,
                    species_level=False):
    frozen_root = Path(frozen_dir).resolve()
    out_root = Path(out_dir).resolve()
    if out_root == frozen_root or frozen_root in out_root.parents:
        raise ValueError("Output directory must be outside the frozen dataset")
    out_root.mkdir(parents=True, exist_ok=True)

    receipt_path = frozen_root / "receipt.json"
    dataset_receipt_sha = checksum(receipt_path)
    seal = json.loads(receipt_path.read_bytes())
    if seal.get("status") != "frozen":
        raise ValueError(f"Dataset is not frozen: {receipt_path}")
    for required in ("manifest.jsonl.gz", "class-counts.json", "classes.json", "train.txt"):
        if required not in seal.get("files", {}):
            raise ValueError(f"Frozen receipt is missing {required}")
        check_file(local_child(frozen_root, required), seal["files"][required])

    class_counts = json.loads((frozen_root / "class-counts.json").read_bytes())
    train_class_counts = class_counts["train"]["images"]
    classes = json.loads((frozen_root / "classes.json").read_bytes())
    names = {int(row["id"]): row["name"] for row in classes}
    if species_level:
        species_names = sorted({str(row["species"]) for row in classes})
        sp_to_id = {sp: i for i, sp in enumerate(species_names)}
        cid_to_sp = {int(row["id"]): sp_to_id[str(row["species"])] for row in classes}
        sp_counts = Counter()
        for cid_str, cnt in train_class_counts.items():
            sp_counts[cid_to_sp[int(cid_str)]] += int(cnt)
        sp_factors = compute_class_repeat_factors({str(k): v for k, v in sp_counts.items()}, threshold, max_repeat)
        factors = {cid: sp_factors.get(cid_to_sp[cid], 1) for cid in names}
    else:
        factors = compute_class_repeat_factors(train_class_counts, threshold, max_repeat)

    expected_train = [
        str(local_child(frozen_root, line.strip()))
        for line in (frozen_root / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_set = set(expected_train)
    if len(expected_train) != len(expected_set) or not expected_train:
        raise ValueError("Frozen train.txt is empty or contains duplicate paths")

    entries = []
    seen = set()
    base_background_images = 0
    rfs_extra_entries = 0
    repeat_histogram = Counter()
    rfs_class_refs = Counter()
    with gzip.open(frozen_root / "manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            image = str(local_child(frozen_root, row["image"]))
            if image not in expected_set or image in seen:
                raise ValueError(f"Manifest and train.txt disagree on {image}")
            seen.add(image)
            cids = sorted({int(cid) for cid in (row.get("class_ids") or [])})
            if not cids:
                base_background_images += 1
                rep = 1
            else:
                rep = max(factors.get(cid, 1) for cid in cids)
            repeat_histogram[rep] += 1
            rfs_extra_entries += rep - 1
            for _ in range(rep):
                entries.append(image)
            for cid in cids:
                rfs_class_refs[cid] += rep

    if len(seen) != len(expected_set):
        raise ValueError(f"Manifest train count {len(seen)} != train.txt count {len(expected_set)}")

    cp_rows = []
    cp_receipt_sha = None
    cp_class_refs = Counter()
    if copypaste_receipt is not None:
        cp_rows, cp_receipt_sha, _ = load_verified_copypaste(Path(copypaste_receipt), dataset_receipt_sha)
        for item in cp_rows:
            entries.append(item["image"])
            for cid in set(item["class_ids"]):
                cp_class_refs[cid] += 1

    rng = random.Random(int(seed))
    rng.shuffle(entries)

    manifest_out = out_root / "train-rfs.txt"
    tmp_manifest = manifest_out.with_name(f".{manifest_out.name}.{os.getpid()}.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as stream:
        for path_str in entries:
            stream.write(path_str + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp_manifest.replace(manifest_out)

    class_summary = []
    for cid in sorted(names):
        orig_n = int(train_class_counts.get(str(cid), 0))
        class_summary.append({
            "class_id": cid,
            "name": names[cid],
            "original_train_images": orig_n,
            "repeat_factor": factors.get(cid, 1),
            "rfs_effective_images": int(rfs_class_refs.get(cid, 0)),
            "copypaste_added_images": int(cp_class_refs.get(cid, 0)),
            "total_effective_images": int(rfs_class_refs.get(cid, 0) + cp_class_refs.get(cid, 0)),
        })
    summary_path = out_root / "class-repeat-summary.json"
    write_json(summary_path, class_summary)

    bucket_expansion = {}
    for bname, low, high in BUCKET_RANGES:
        matched = [
            row for row in class_summary
            if row["original_train_images"] >= low and (high is None or row["original_train_images"] <= high)
        ]
        orig_sum = sum(r["original_train_images"] for r in matched)
        eff_sum = sum(r["total_effective_images"] for r in matched)
        bucket_expansion[bname] = {
            "classes": len(matched),
            "original_refs": orig_sum,
            "effective_refs": eff_sum,
            "expansion_ratio": round(eff_sum / orig_sum, 3) if orig_sum else 0.0,
        }

    receipt = {
        "status": "complete",
        "kind": "rfs_plus_copypaste_train_manifest" if cp_rows else "rfs_train_manifest",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_receipt": str(receipt_path),
        "dataset_receipt_sha256": dataset_receipt_sha,
        "train_manifest": manifest_out.name,
        "train_manifest_sha256": checksum(manifest_out),
        "class_repeat_summary": summary_path.name,
        "class_repeat_summary_sha256": checksum(summary_path),
        "params": {
            "threshold": int(threshold),
            "max_repeat": int(max_repeat),
            "seed": int(seed),
            "species_level": bool(species_level),
        },
        "base_train_images": len(seen),
        "base_background_images": base_background_images,
        "rfs_extra_entries": rfs_extra_entries,
        "copypaste_images": len(cp_rows),
        "copypaste_receipt": str(Path(copypaste_receipt).resolve()) if copypaste_receipt else None,
        "copypaste_receipt_sha256": cp_receipt_sha,
        "total_train_entries": len(entries),
        "expansion_percent": round((len(entries) - len(seen)) / len(seen) * 100.0, 3),
        "repeat_histogram": {str(k): v for k, v in sorted(repeat_histogram.items())},
        "bucket_expansion": bucket_expansion,
    }
    receipt_out = out_root / "rfs-receipt.json"
    write_json(receipt_out, receipt)
    return receipt_out, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True, help="Frozen dataset directory containing receipt.json")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the frozen dataset")
    parser.add_argument("--threshold", type=int, default=80, help="Class count threshold N_thresh (A: 80, B/C: 200)")
    parser.add_argument("--max-repeat", type=int, default=5, help="Maximum repeat factor r_max (A: 5, B/C: 8)")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic shuffle seed")
    parser.add_argument("--copypaste-receipt", type=Path, default=None, help="Optional rare copy-paste receipt.json")
    parser.add_argument("--species-level", action="store_true", help="Compute repeat factors from 431 species counts")
    args = parser.parse_args()
    os.umask(0o077)
    receipt_out, receipt = build_rfs_split(
        args.frozen, args.out,
        threshold=args.threshold, max_repeat=args.max_repeat, seed=args.seed,
        copypaste_receipt=args.copypaste_receipt, species_level=args.species_level,
    )
    print(
        f"{checksum(receipt_out)}  {receipt_out} "
        f"(base={receipt['base_train_images']} +rfs={receipt['rfs_extra_entries']} "
        f"+cp={receipt['copypaste_images']} -> total={receipt['total_train_entries']}, "
        f"+{receipt['expansion_percent']}%)"
    )


if __name__ == "__main__":
    main()
