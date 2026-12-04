#!/usr/bin/env python3
"""Collect calibrated training reviews and independently reviewed held-out labels."""

import argparse
from collections import Counter, defaultdict
import datetime as dt
import gzip
import json
import os
from pathlib import Path
import tempfile

from pbiomon_freeze_dataset import capture_link_groups
from pbiomon_legacy_partitions import emit, records
from pbiomon_sync import resource_key
from pbiomon_train import check_file, checksum, local_child, write_json


def input_records(file):
    return records(file, compressed=file.suffix == ".gz")


def calibration(path, source_sha):
    seal = json.loads(path.read_bytes())
    if (
        seal["status"] != "training_visual_calibration_approved"
        or seal["source_review_sha256"] != source_sha
        or not seal["accepted_model_screen_strata"]
        or not seal["review_record_sha256"]
    ):
        raise ValueError("Training geometry support requires reviewed calibration from this source snapshot")
    review = check_file(local_child(path.parent.resolve(), seal["review_record"]), seal["review_record_sha256"])
    held = {(row["resource_key"], row["frame_id"]) for row in input_records(review)
            if row["decision"] != "visual_pass"}
    return seal["quality_rule"], {tuple(entry) for entry in seal["accepted_model_screen_strata"]}, held


def reviewed_training(directory, source_receipt, calibration_path, counts, omissions, displayed):
    receipt = json.loads((directory / "receipt.json").read_bytes())
    source = json.loads(source_receipt.read_bytes())
    if (
        receipt["status"] != "full_media_screen_complete"
        or receipt["review_receipt_sha256"] != checksum(source_receipt)
        or source["status"] != "whole_archive_review_prepared"
        or receipt["shards"] != list(range(source["shards"]))
    ):
        raise ValueError("The planned training picture review is incomplete")
    rule, accepted, held = calibration(calibration_path, receipt["review_receipt_sha256"])
    for n in receipt["shards"]:
        shard = directory / f"{n:02x}"
        shard_sha = receipt["shard_receipts"][str(n)]
        seal_path = check_file(shard / "receipt.json", shard_sha)
        seal = json.loads(seal_path.read_bytes())
        if (
            seal["status"] != "picture_review_screened"
            or seal["input"]["review_receipt_sha256"] != receipt["review_receipt_sha256"]
            or seal["input"]["partition_scope"] != "training"
            or seal.get("quality_rule") != rule
        ):
            raise ValueError(f"Shard belongs to a different picture review: {n}")
        manifest = check_file(shard / "review-results.jsonl.gz", seal["files"]["review-results.jsonl.gz"])
        n_seen = 0
        for row in records(manifest):
            n_seen += 1
            if "photo_identity" in row and row["photo_identity"]:
                previous = displayed.setdefault(row["media_sha256"], row["photo_identity"])
                if previous != row["photo_identity"]:
                    raise ValueError("One original received conflicting displayed-pixel identities")
            status = row["status"]
            if status != "detectors_support_review":
                counts[status] += 1
                emit(omissions, {k: row[k] for k in ("resource_key", "frame_id", "status")})
                continue
            if row["split"] != "train":
                raise ValueError("Detector support cannot approve held-out data")
            if (row["resource_key"], row["frame_id"]) in held:
                counts["training_visual_witness_requires_review"] += 1
                emit(omissions, {"resource_key": row["resource_key"], "frame_id": row["frame_id"],
                                 "status": "training_visual_witness_requires_review"})
                continue
            multiplicity = "single_target" if len(row["selected_boxes"]) == 1 else "multiple_targets"
            if (row["type"], multiplicity) not in accepted:
                counts["training_visual_review_needed"] += 1
                emit(omissions, {"resource_key": row["resource_key"], "frame_id": row["frame_id"],
                                 "status": "training_visual_review_needed"})
                continue
            verification = f"Training-only picture review and visual calibration. Shard receipt SHA256 {shard_sha}."
            boxes = []
            for box in row["selected_boxes"]:
                boxes.append({
                    **box, "coordinate_evidence": verification,
                })
            counts["calibrated_training_frames"] += 1
            yield {
                "type": row["type"], "resource_id": row["resource_id"], "media_sha256": row["media_sha256"],
                "bundle_sha256": row["bundle_sha256"], "split": "train",
                "group_id": capture_group(row), "frames": [{
                    "frame_id": row["frame_id"], "ts_ms": None, "display_size": row["display_size"],
                    "complete": True, "review_evidence": verification, "boxes": boxes,
                }],
            }
        if n_seen != seal["input"]["candidate_refs"]:
            raise ValueError(f"Incomplete training picture dispositions for shard {n}")


def capture_group(row):
    unit, end = row.get("monitor_unit"), row.get("captured_at")
    return f"{unit}:{end[:10]}" if unit and end else row["media_sha256"]


def frame_signature(frame):
    w, h = frame["display_size"]
    return sorted(
        (b["species"], b["gender"], b["age"],
         tuple(round(p / s, 5) for p, s in zip(b["xyxy"], (w, h, w, h))))
        for b in frame["boxes"]
    )


def load_near_matches(path):
    if path is None:
        return set()
    return {
        (row["resource_key"], row["frame_id"]) for row in input_records(path)
        if row["historical_neighbors_mae_le_5"] > 0
    }


def legacy_baseline(root):
    seal = json.loads((root / "receipt.json").read_bytes())
    if seal["status"] != "frozen":
        raise ValueError("The previous dataset was not sealed")
    path = check_file(root / "manifest.jsonl.gz", seal["files"]["manifest.jsonl.gz"])
    return {row["original_sha256"]: row["split"] for row in records(path) if row["origin"] == "legacy"}


def collect(args, target):
    counts = Counter()
    displayed = {}
    original = defaultdict(dict)
    pictures = {}
    if args.heldout_identities:
        for row in input_records(args.heldout_identities):
            sha, pixels = row["media_sha256"], row["displayed_rgb_sha256"]
            if displayed.setdefault(sha, pixels) != pixels:
                raise ValueError("Independent views disagree on displayed pixels for one original")
    manual = list(input_records(args.manual_training)) if args.manual_training else []
    independent = list(input_records(args.independent)) if args.independent else []
    if any(row["split"] != "train" for row in manual) or any(row["split"] not in ("val", "test") for row in independent):
        raise ValueError("Manual training and independent review approvals must have distinct split roles")
    with gzip.open(target / "review-dispositions.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as omissions:
        approved = [
            *input_records(args.previous), *independent, *manual,
            *reviewed_training(args.training_review, args.source_review, args.calibration, counts, omissions, displayed),
        ]
        for row in independent:
            if pixels := row.get("displayed_rgb_sha256"):
                if displayed.setdefault(row["media_sha256"], pixels) != pixels:
                    raise ValueError("Independent visual approval has a changed displayed identity")
        links_expected, links = capture_link_groups(args.capture_links, display_groups=displayed)
        overlaps = defaultdict(dict)
        for row in records(check_file(args.legacy_partitions / "archive-photo-overlap.jsonl.gz",
                                      json.loads((args.legacy_partitions / "receipt.json").read_bytes())
                                      ["files"]["archive-photo-overlap.jsonl.gz"])):
            overlaps[row["resource_key"]] = row
        near = load_near_matches(args.near_legacy_video)
        legacy = legacy_baseline(args.legacy_frozen)
        members = defaultdict(set)
        old_blocked_groups = {links[row["media_sha256"]] for row in overlaps.values()
                              if "train" in row["exact_legacy_splits"] and row["media_sha256"] in links}
        for approval in approved:
            media = approval["media_sha256"]
            members[("source", media)].add(approval["split"])
            if media in links:
                members[("known_capture", links[media])].add(approval["split"])
            if media in displayed:
                members[("display", displayed[media])].add(approval["split"])
            members[("event", approval["group_id"])].add(approval["split"])

        entries = {}
        conflicts = set()
        for approval in approved:
            sha, split, kind = approval["media_sha256"], approval["split"], approval["type"]
            if split not in ("train", "val", "test"):
                raise ValueError("Full review approval uses an invalid split")
            key = resource_key(kind, approval["resource_id"])
            if key in links_expected and links_expected[key] != sha:
                raise ValueError(f"Media identity changed in a reviewed capture group: {key}")
            group = links.get(sha)
            display = displayed.get(sha)
            source_conflict = any(len(members[identity]) > 1 for identity in (
                ("source", sha), ("known_capture", group), ("display", display), ("event", approval["group_id"]),
            ))
            overlap = overlaps.get(key)
            reason = None
            if source_conflict:
                reason = "exact_or_capture_group_crosses_split"
            elif split != "train" and group in old_blocked_groups:
                reason = "capture_group_matches_legacy_training"
            elif kind == "PHOTO":
                if not overlap or overlap["media_sha256"] != sha:
                    reason = "missing_or_changed_legacy_overlap_record"
                elif split == "train" and sha in legacy:
                    reason = "already_in_frozen_legacy_data"
                elif split != "train" and "train" in overlap["exact_legacy_splits"]:
                    reason = "heldout_exact_legacy_match"
                elif split != "train" and sha in legacy and legacy[sha] != split:
                    reason = "matches_legacy_sample_in_another_split"
                elif (split != "train" and "train" in overlap["same_name_legacy_splits"]
                      and not approval.get("filename_match_clearance")):
                    reason = "heldout_legacy_filename_requires_review"
            for frame in approval["frames"]:
                number = frame["frame_id"]
                case = (key, number)
                why = reason
                if why is None and split != "train" and kind == "VIDEO" and case in near:
                    why = "heldout_video_has_legacy_thumbnail_match"
                if why:
                    counts[why] += 1
                    emit(omissions, {"resource_key": key, "frame_id": number, "status": why})
                    continue
                picture = (kind, display or sha, number)
                label = frame_signature(frame)
                if picture in pictures:
                    previous_label, previous_case = pictures[picture]
                    if label != previous_label:
                        conflicts.add(previous_case)
                        counts["same_picture_conflicting_labels"] += 1
                        emit(omissions, {"resource_key": key, "frame_id": number, "status":"same_picture_conflicting_labels"})
                    else:
                        counts["exact_reviewed_picture_duplicate"] += 1
                        emit(omissions, {"resource_key": key, "frame_id": number, "status":"exact_reviewed_picture_duplicate"})
                    continue
                pictures[picture] = label, case
                original[key][number] = frame
                entries[key] = {k: v for k, v in approval.items() if k != "frames"}
        for key, number in conflicts:
            original[key].pop(number, None)
            counts["same_picture_conflicting_labels"] += 1
            emit(omissions, {"resource_key": key, "frame_id": number, "status":"same_picture_conflicting_labels"})

    classes = set()
    totals = Counter()
    approval_index = target / "accepted-archive.jsonl"
    with approval_index.open("x", encoding="utf-8") as output:
        for key, frames in original.items():
            if not frames:
                continue
            entry = entries[key]
            frames = list(frames.values())
            totals[f"{entry['split']}:{entry['type']}"] += len(frames)
            for frame in frames:
                classes.update((box["species_id"], box["species"], box["gender"], box["age"]) for box in frame["boxes"])
            emit(output, {**entry, "frames": frames})
    if not all(any(totals[f"{split}:{kind}"] for kind in ("PHOTO", "VIDEO")) for split in ("train", "val", "test")):
        raise ValueError("The full review must retain independent data in all three splits")
    names = ("species_id", "species", "gender", "age")
    write_json(target / "approved-classes.json", [dict(zip(names, key)) for key in sorted(classes)])
    files = ("accepted-archive.jsonl", "approved-classes.json", "review-dispositions.jsonl.gz")
    write_json(target / "receipt.json", {
        "status": "full_archive_reviews_collected", "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "training_picture_review_sha256": checksum(args.training_review / "receipt.json"),
        "source_review_sha256": checksum(args.source_review),
        "legacy_frozen_receipt_sha256": checksum(args.legacy_frozen / "receipt.json"),
        "calibration_sha256": checksum(args.calibration), "prior_reviews_sha256": checksum(args.previous),
        "independent_reviews_sha256": checksum(args.independent) if args.independent else None,
        "heldout_identity_sha256": checksum(args.heldout_identities) if args.heldout_identities else None,
        "manual_training_reviews_sha256": checksum(args.manual_training) if args.manual_training else None,
        "counts": dict(totals), "review_status_counts": dict(counts),
        "files": {name: checksum(target / name) for name in files},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-review", "source-review", "calibration", "previous", "legacy-partitions", "legacy-frozen", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("independent", "manual-training", "heldout-identities", "capture-links", "near-legacy-video"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as temp:
        target = Path(temp)
        collect(args, target)
        target.rename(args.out)
    print((args.out / "receipt.json").read_text(), end="")


if __name__ == "__main__":
    main()
