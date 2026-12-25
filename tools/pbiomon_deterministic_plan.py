#!/usr/bin/env python3
"""Build a deterministic, detector-free archive + legacy training plan with 1-FPS video sampling."""

import argparse
from collections import Counter, defaultdict
import datetime as dt
import gzip
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from pbiomon_classes import class_key, load_registry
from pbiomon_freeze_dataset import (
    BoxGeometryError, LEGACY_EDGE_TOLERANCE, box_pixels, capture_link_groups,
    check_training_box, photo_identity_groups, reviewed_traits,
    verified_prefix_index, verified_prefix_inputs, verified_segment_index, verified_segment_inputs,
)
from pbiomon_legacy_partitions import emit, photo_keys, records
from pbiomon_mixed_split import ConnectedGroups
from pbiomon_small_class_split import DEFAULT_MAX_TEST_RATIO, Group, choose_test_groups, small_classes
from pbiomon_species_canonical import DEFAULT_CANONICAL_CONFIG, load_canonical_rules
from pbiomon_sync import annotation_bundle, digest as bundle_digest, resource_key
from pbiomon_train import check_file, checksum, local_child, write_json


CANVAS_MAX_W = 600.0
CANVAS_MAX_H = 440.0
# Non-AI boxes slightly exceeding 600x440 (e.g. 604x384 or 378x444) are overshot
# canvas coordinates rather than raw full-resolution pixel coordinates.
CANVAS_OVERSHOOT_MARGIN = 20.0
MIXED_SPACE_DUPLICATE_IOU = 0.50
SAME_PICTURE_CONSISTENT_IOU = 0.50
DEFAULT_VIDEO_INTERVAL_MS = 1000


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def numeric_box(raw):
    return (
        all(type(raw.get(k)) in (int, float) and math.isfinite(raw[k])
            for k in ("left", "top", "width", "height"))
        and math.isfinite(raw["left"] + raw["width"])
        and math.isfinite(raw["top"] + raw["height"])
    )


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def resolve_box_space(raw, kind, display_size, photo_geometry):
    """Deterministically resolve the coordinate space and display xyxy for one box."""
    if not numeric_box(raw) or raw["width"] <= 0 or raw["height"] <= 0:
        raise BoxGeometryError("Source box has non-positive or invalid coordinates", "invalid_box_numbers")
    if raw["left"] < 0 or raw["top"] < 0:
        raise BoxGeometryError("Source box has negative coordinates", "invalid_box_numbers")

    if kind == "VIDEO":
        if raw.get("coordinateSpace") == "canvas":
            raise BoxGeometryError("Video box cannot use photo canvas coordinates", "invalid_video_space")
        xyxy = box_pixels(raw, "display_pixels", display_size)
        check_training_box(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1], display_size)
        return "display_pixels", list(xyxy)

    raw_w, raw_h, _ = photo_geometry
    right = raw["left"] + raw["width"]
    bottom = raw["top"] + raw["height"]
    cspace = raw.get("coordinateSpace")

    if cspace == "canvas":
        space = "canvas_600x440"
    elif raw.get("isAI") is True or cspace == "source":
        space = "raw_pixels"
    elif right <= CANVAS_MAX_W and bottom <= CANVAS_MAX_H:
        space = "canvas_600x440"
    elif right <= CANVAS_MAX_W + CANVAS_OVERSHOOT_MARGIN and bottom <= CANVAS_MAX_H + CANVAS_OVERSHOOT_MARGIN:
        raise BoxGeometryError("Canvas box slightly exceeds 600x440 boundary", "canvas_overshoot")
    elif right > raw_w or bottom > raw_h:
        if right <= 65536.0 and bottom <= 65536.0:
            space = "raw_65536"
        else:
            raise BoxGeometryError("Source box exceeds 65536 coordinate scale", "box_exceeds_65536")
    else:
        space = "raw_pixels"

    xyxy = box_pixels(raw, space, display_size, photo_geometry)
    check_training_box(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1], display_size)
    return space, list(xyxy)


def has_mixed_space_duplicate_boxes(resolved_boxes):
    """Detect photos carrying both legacy raw_65536 and canvas_600x440 boxes on the same animal."""
    big = [b for b in resolved_boxes if b["coordinate_space"] == "raw_65536"]
    small = [b for b in resolved_boxes if b["coordinate_space"] == "canvas_600x440"]
    if not big or not small:
        return False
    return any(box_iou(b1["xyxy"], b2["xyxy"]) >= MIXED_SPACE_DUPLICATE_IOU for b1 in big for b2 in small)


def load_video_frame_references(decoded_dir, prefix_dirs, segment_dirs):
    """Load verified decoded display sizes and timestamps (in milliseconds) for archive videos."""
    # Map: media_sha256 -> {frame_id: (display_size, ts_ms, source_kind, recovered_path, recovered_sha)}
    refs = defaultdict(dict)
    if decoded_dir is not None:
        receipt = json.loads((decoded_dir / "receipt.json").read_bytes())
        if receipt["status"] != "annotation_reference_review_index_checked":
            raise ValueError(f"Decoded review index not checked: {decoded_dir}")
        manifest = check_file(
            decoded_dir / "decoded-frame-review-evidence.jsonl.gz",
            receipt["files"]["decoded-frame-review-evidence.jsonl.gz"],
        )
        for row in records(manifest):
            sha = row["approval_header"]["media_sha256"]
            rotations = {item["rotation"] or 0 for item in row["coded_stream_geometry"]}
            rotation = next(iter(rotations)) if len(rotations) == 1 else None
            if rotation not in (0, 90, -90, 180, -180, 270, -270):
                continue
            by_frame = refs[sha]
            for frame_row in row["frames"]:
                # frame_fields: [frame_id, raw_source_times_ms (list), relative_to_first_decode_us,
                #                relative_to_container_us, coded_width, coded_height]
                fid = frame_row[0]
                raw_times_ms = frame_row[1]
                rel_first_us = frame_row[2]
                if rel_first_us is not None:
                    ts_ms = float(rel_first_us) / 1000.0
                elif isinstance(raw_times_ms, list) and raw_times_ms:
                    ts_ms = float(raw_times_ms[0])
                elif isinstance(raw_times_ms, (int, float)):
                    ts_ms = float(raw_times_ms)
                else:
                    ts_ms = None
                width, height = frame_row[4], frame_row[5]
                size = (height, width) if abs(rotation) in (90, 270) else (width, height)
                prev = by_frame.setdefault(fid, (size, ts_ms, "decoded_reference", None, None))
                if prev[0] != size:
                    raise ValueError(f"Conflicting decoded display sizes for {sha} frame {fid}")

    for kind, roots, inputs, load in (
        ("verified_prefix", prefix_dirs or (), verified_prefix_inputs, verified_prefix_index),
        ("verified_segment", segment_dirs or (), verified_segment_inputs, verified_segment_index),
    ):
        for folder in roots:
            for sha, frames in load(inputs(folder)).items():
                by_frame = refs[sha]
                for (_, _, fid), row in frames.items():
                    recovered = (tuple(row["size"]), None, kind, str(row["jpeg"]), row["jpeg_sha256"])
                    prev = by_frame.setdefault(fid, recovered)
                    if prev[0] != recovered[0] or (prev[4] and prev[4] != recovered[4]):
                        raise ValueError(f"Conflicting recovery frame for {sha} frame {fid}")
    return refs


def sample_video_frames_by_interval(frames, interval_ms):
    """Select at most 1 frame per time bucket (e.g. 1000 ms = 1 FPS).

    Within each bucket, pick the frame covering the most distinct small classes,
    then the most boxes, then the earliest frame_id.
    """
    if interval_ms <= 0 or not frames:
        return list(frames), 0

    buckets = defaultdict(list)
    for frame in frames:
        ts = frame.get("decoded_timestamp_ms")
        if ts is None:
            ts = frame.get("ts_ms")
        if ts is None:
            # Fallback assuming 30 FPS if no timestamp metadata is present.
            ts = frame["frame_id"] * (1000.0 / 30.0)
        bucket = int(math.floor(max(0.0, float(ts)) / interval_ms))
        buckets[bucket].append(frame)

    kept = []
    for bucket in sorted(buckets):
        candidates = buckets[bucket]
        best = min(
            candidates,
            key=lambda f: (-len(small_classes(f)), -len(f["boxes"]), f["frame_id"]),
        )
        kept.append(best)
    kept.sort(key=lambda f: f["frame_id"])
    return kept, len(frames) - len(kept)


def frame_signature(frame):
    w, h = frame["display_size"]
    return sorted(
        (
            b["species"], b["gender"], b["age"],
            tuple(round(p / s, 5) for p, s in zip(b["xyxy"], (w, h, w, h))),
        )
        for b in frame["boxes"]
    )


def frames_have_consistent_labels(ref_frame, other_frame):
    """Return True if two annotations of the same picture agree on class multiset and box overlap."""
    ref_classes = sorted((b["species"], b["gender"], b["age"]) for b in ref_frame["boxes"])
    other_classes = sorted((b["species"], b["gender"], b["age"]) for b in other_frame["boxes"])
    if ref_classes != other_classes:
        return False
    rw, rh = ref_frame["display_size"]
    ow, oh = other_frame["display_size"]
    if (rw, rh) != (ow, oh):
        return False
    # Greedy 1-to-1 matching within each identical (species, gender, age) class
    used = set()
    for rb in ref_frame["boxes"]:
        rcls = (rb["species"], rb["gender"], rb["age"])
        best_idx, best_iou = None, -1.0
        for idx, ob in enumerate(other_frame["boxes"]):
            if idx in used:
                continue
            if (ob["species"], ob["gender"], ob["age"]) != rcls:
                continue
            ov = box_iou(rb["xyxy"], ob["xyxy"])
            if ov > best_iou:
                best_iou, best_idx = ov, idx
        if best_idx is None or best_iou < SAME_PICTURE_CONSISTENT_IOU:
            return False
        used.add(best_idx)
    return True


def archive_camera_day_group(filename, monitor_unit, captured_at, fallback_id):
    """Build a burst-safe capture group for archive photos using camera prefix + date."""
    day = captured_at[:10] if isinstance(captured_at, str) and len(captured_at) >= 10 else None
    cam = None
    if isinstance(filename, str) and filename:
        stem = Path(filename).stem
        parsed_event = photo_keys({"image": stem + ".jpg"})[1]
        if parsed_event:
            cam = parsed_event[0]
            day = day or parsed_event[1]
        else:
            parts = stem.split("-")
            if len(parts) >= 3:
                cam = "-".join(parts[:2]).casefold()
    if cam and day:
        return f"camday:{cam}:{day}"
    if monitor_unit and day:
        return f"unitday:{monitor_unit}:{day}"
    return fallback_id


def scan_archive_deterministic(
    archive,
    video_refs,
    *,
    video_interval_ms=DEFAULT_VIDEO_INTERVAL_MS,
    excluded_media_shas=None,
    canonical_rules=None,
    excluded_stream=None,
):
    """Scan done archive resources from SQLite using strict deterministic rules only.

    - Zero model inference.
    - Zero species alias merging (exact species_name preserved verbatim).
    - Deterministic coordinate projection and box geometry checks.
    - Mixed-space duplicate boxes (raw_65536 + canvas_600x440 on same animal) excluded.
    - Video frames sampled to 1 frame per `video_interval_ms`.
    """
    excluded_media_shas = set(excluded_media_shas or ())
    db_uri = (archive / "state/state.sqlite").resolve().as_uri() + "?mode=ro"
    counts = Counter()
    resources = {}  # (type, resource_id) -> approval dict (before split/dedup)
    archive_filenames = {}  # (type, resource_id) -> (media_sha256, filename_stem)

    with sqlite3.connect(db_uri, uri=True, timeout=30) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        run = db.execute(
            "SELECT run_id, status, end_date, finished_at FROM runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        source_run = list(run) if run else None
        rows = db.execute("""
            SELECT r.resource_type, r.resource_id, r.resource_key, r.metadata_json, r.status,
                   r.file_path, r.sha256, r.byte_size, r.width, r.height, r.media_json,
                   r.annotation_revision, r.saved_revision, r.annotation_dirty,
                   a.species_id, a.species_name, a.annotation_json, a.annotation_hash,
                   a.first_seen_at, a.changed_at, a.source_page
              FROM resources r LEFT JOIN annotations a USING(resource_type, resource_id)
             WHERE r.status='done'
             ORDER BY r.resource_type, r.resource_id, a.species_id
        """)

        for (kind, uid), batch in groupby(rows, key=lambda r: (r["resource_type"], r["resource_id"])):
            group = list(batch)
            res = group[0]
            key = res["resource_key"]
            sha = res["sha256"]
            if key != resource_key(kind, uid):
                raise ValueError(f"Resource key mismatch: {key}")

            counts[f"{kind}:resources_seen"] += 1
            source_rows = [r for r in group if r["species_id"] is not None]
            if not source_rows:
                counts[f"{kind}:excluded:missing_final_identification"] += 1
                continue

            if res["annotation_dirty"] or res["saved_revision"] != res["annotation_revision"]:
                counts[f"{kind}:excluded:archive_revision_pending"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": key, "frame_id": None, "status": "archive_revision_pending"})
                continue

            bundle = annotation_bundle(res, source_rows)
            version = bundle_digest(bundle)
            rel_bundle = Path("raw/annotations") / kind / key[:2] / key / (version + ".json")
            if not (archive / rel_bundle).is_file():
                counts[f"{kind}:excluded:immutable_bundle_missing"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": key, "frame_id": None, "status": "immutable_bundle_missing"})
                continue
            if not sha or not res["file_path"] or not local_child(archive, res["file_path"]).is_file():
                counts[f"{kind}:excluded:media_missing"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": key, "frame_id": None, "status": "media_missing"})
                continue
            if sha in excluded_media_shas:
                counts[f"{kind}:excluded:source_media_integrity_or_decode_failed"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": key, "frame_id": None,
                                           "status": "source_media_integrity_or_decode_failed"})
                continue

            meta = bundle["resource"]
            filename = meta.get("fileName")
            stem = Path(filename).stem.casefold() if filename else None
            archive_filenames[(kind, uid)] = (sha, stem)
            monitor_unit = meta.get("monitorUnitId")
            captured_at = meta.get("capturedAt")
            photo_group = archive_camera_day_group(filename, monitor_unit, captured_at, f"{kind}:{uid}")
            group_id = photo_group if kind == "PHOTO" else f"VIDEO:{uid}"

            # Parse annotations verbatim (NO species alias merging!)
            parsed_annos = []
            unboxed_species = []
            has_any_box = False
            latest_identified_at = ""
            for r, raw in zip(source_rows, bundle["annotations"]):
                final = raw["finalIdentification"]
                ident_at = final.get("identifiedAt") or ""
                if ident_at > latest_identified_at:
                    latest_identified_at = ident_at
                boxes = final.get("boxes") or []
                attrs = final.get("attributes")
                if boxes:
                    has_any_box = True
                else:
                    unboxed_species.append(r["species_id"])
                parsed_annos.append((r["species_id"], r["species_name"], boxes, attrs))

            if not has_any_box:
                counts[f"{kind}:excluded:no_boxes"] += 1
                continue

            if kind == "PHOTO":
                if unboxed_species:
                    counts["PHOTO:excluded:photo_species_without_target_box"] += 1
                    if excluded_stream:
                        emit(excluded_stream, {"resource_key": key, "frame_id": None,
                                               "status": "photo_species_without_target_box"})
                    continue
                w, h = res["width"], res["height"]
                orientation = json.loads(res["media_json"] or "{}").get("exif_orientation")
                if orientation is None:
                    orientation = 1
                if any(type(side) is not int or side < 10 for side in (w, h)) or orientation not in range(9):
                    counts["PHOTO:excluded:unknown_photo_geometry"] += 1
                    continue
                photo_geometry = (w, h, orientation)
                display_size = [h, w] if orientation in (5, 6, 7, 8) else [w, h]

                resolved_boxes = []
                fail_reason = None
                had_excluded_species = False
                for sid, sname, boxes, attrs in parsed_annos:
                    for bidx, raw_box in enumerate(boxes):
                        try:
                            gender, age, attr_idx, assoc = reviewed_traits({}, raw_box, attrs)
                        except ValueError as err:
                            fail_reason = str(err)
                            break
                        if canonical_rules is not None:
                            canon_tuple, _ = canonical_rules.resolve_class_tuple(
                                sname, gender, age, source_name=filename,
                            )
                            if canon_tuple is None:
                                had_excluded_species = True
                                counts["PHOTO:box_excluded:non_target_species"] += 1
                                continue
                            box_species, gender, age = canon_tuple
                        else:
                            box_species = sname
                        try:
                            space, xyxy = resolve_box_space(raw_box, "PHOTO", tuple(display_size), photo_geometry)
                        except BoxGeometryError as err:
                            fail_reason = err.reason or str(err)
                            break
                        resolved_boxes.append({
                            "species_id": sid,
                            "species": box_species,
                            "box_index": bidx,
                            "gender": gender,
                            "age": age,
                            "attribute_index": attr_idx,
                            "association_evidence": assoc,
                            "coordinate_space": space,
                            "xyxy": xyxy,
                            "coordinate_evidence": f"Deterministic rule ({space}); no detector screening.",
                        })
                    if fail_reason:
                        break
                if not fail_reason and has_mixed_space_duplicate_boxes(resolved_boxes):
                    fail_reason = "mixed_space_duplicate_boxes"
                if fail_reason or not resolved_boxes:
                    reason = fail_reason or ("excluded_non_target_species" if had_excluded_species else "no_valid_boxes")
                    counts[f"PHOTO:excluded:{reason}"] += 1
                    if excluded_stream:
                        emit(excluded_stream, {"resource_key": key, "frame_id": None, "status": reason})
                    continue

                resources[(kind, uid)] = {
                    "type": "PHOTO",
                    "resource_id": uid,
                    "media_sha256": sha,
                    "bundle_sha256": version,
                    "group_id": group_id,
                    "_identified_at": latest_identified_at,
                    "frames": [{
                        "frame_id": None,
                        "ts_ms": None,
                        "display_size": display_size,
                        "complete": True,
                        "review_evidence": "Deterministic source-annotation validation; exact species_name; no detector screening.",
                        "boxes": resolved_boxes,
                    }],
                }
                counts["PHOTO:valid_before_dedup"] += 1
            else:
                by_frame = defaultdict(list)
                for sid, sname, boxes, attrs in parsed_annos:
                    for bidx, raw_box in enumerate(boxes):
                        fid = raw_box.get("frameId")
                        if type(fid) is not int or fid < 0:
                            counts["VIDEO:excluded:unlocated_box"] += 1
                            continue
                        by_frame[fid].append((sid, sname, bidx, raw_box, attrs))

                vid_refs = video_refs.get(sha, {})
                valid_frames = []
                for fid in sorted(by_frame):
                    counts["VIDEO:source_frames_seen"] += 1
                    ref = vid_refs.get(fid)
                    if ref is None:
                        counts["VIDEO:excluded:no_verified_decoded_frame_geometry"] += 1
                        continue
                    size_tuple, decoded_ts_ms, ref_kind, _, _ = ref
                    display_size = list(size_tuple)
                    resolved_boxes = []
                    fail_reason = None
                    had_excluded_species = False
                    source_ts_ms = None
                    for sid, sname, bidx, raw_box, attrs in by_frame[fid]:
                        if source_ts_ms is None and raw_box.get("tsMs") is not None:
                            source_ts_ms = raw_box.get("tsMs")
                        try:
                            gender, age, attr_idx, assoc = reviewed_traits({}, raw_box, attrs)
                        except ValueError as err:
                            fail_reason = str(err)
                            break
                        if canonical_rules is not None:
                            canon_tuple, _ = canonical_rules.resolve_class_tuple(
                                sname, gender, age, source_name=filename,
                            )
                            if canon_tuple is None:
                                had_excluded_species = True
                                counts["VIDEO:box_excluded:non_target_species"] += 1
                                continue
                            box_species, gender, age = canon_tuple
                        else:
                            box_species = sname
                        try:
                            space, xyxy = resolve_box_space(raw_box, "VIDEO", size_tuple, None)
                        except BoxGeometryError as err:
                            fail_reason = err.reason or str(err)
                            break
                        resolved_boxes.append({
                            "species_id": sid,
                            "species": box_species,
                            "box_index": bidx,
                            "gender": gender,
                            "age": age,
                            "attribute_index": attr_idx,
                            "association_evidence": assoc,
                            "coordinate_space": space,
                            "xyxy": xyxy,
                            "coordinate_evidence": f"Deterministic decoded frame ({ref_kind}); no detector screening.",
                        })
                    if fail_reason or not resolved_boxes:
                        reason = fail_reason or ("excluded_non_target_species" if had_excluded_species else "no_valid_boxes")
                        counts[f"VIDEO:excluded:{reason}"] += 1
                        continue
                    valid_frames.append({
                        "frame_id": fid,
                        "ts_ms": source_ts_ms,
                        "decoded_timestamp_ms": decoded_ts_ms,
                        "display_size": display_size,
                        "complete": True,
                        "review_evidence": f"Deterministic frame validation ({ref_kind}); 1-FPS sampling; no detector screening.",
                        "boxes": resolved_boxes,
                    })

                if not valid_frames:
                    counts["VIDEO:resources_without_valid_frames"] += 1
                    continue

                counts["VIDEO:valid_frames_before_1fps"] += len(valid_frames)
                sampled_frames, dropped = sample_video_frames_by_interval(valid_frames, video_interval_ms)
                counts["VIDEO:frames_dropped_by_interval_sampling"] += dropped
                counts["VIDEO:valid_frames_after_1fps"] += len(sampled_frames)

                for fr in sampled_frames:
                    fr.pop("decoded_timestamp_ms", None)

                resources[(kind, uid)] = {
                    "type": "VIDEO",
                    "resource_id": uid,
                    "media_sha256": sha,
                    "bundle_sha256": version,
                    "group_id": group_id,
                    "_identified_at": latest_identified_at,
                    "frames": sampled_frames,
                }
                counts["VIDEO:valid_resources_before_dedup"] += 1

    return resources, archive_filenames, counts, source_run


def load_legacy_candidates(legacy_partitions_dir, legacy_registry_path, legacy_test_path, *, canonical_rules=None):
    """Load clean legacy candidates that pass the exact training-box check used by freeze."""
    receipt = json.loads((legacy_partitions_dir / "receipt.json").read_bytes())
    if receipt["status"] != "candidate_partitions":
        raise ValueError("Legacy partitions receipt is not complete")
    manifest = check_file(
        legacy_partitions_dir / "legacy-partitions.jsonl.gz",
        receipt["files"]["legacy-partitions.jsonl.gz"],
    )
    overlap_name = "archive-photo-overlap.jsonl.gz"
    overlaps = {}
    if overlap_name in receipt["files"]:
        overlap_file = check_file(legacy_partitions_dir / overlap_name, receipt["files"][overlap_name])
        for row in records(overlap_file):
            overlaps[row["resource_key"]] = row

    entries, _, _ = load_registry(legacy_registry_path)
    keys = [class_key(row) for row in entries]

    regression_shas = set()
    if legacy_test_path is not None:
        for row in records(legacy_test_path, compressed=legacy_test_path.suffix == ".gz"):
            regression_shas.add(row["sha256"])

    legacy = {}  # sha -> dict(group_id, stem, event, class_keys, is_training_candidate)
    excluded = Counter()
    for row in records(manifest):
        decision, sha = row["decision"], row["sha256"]
        if decision not in ("training_candidate", "regression_candidate"):
            excluded[decision] += 1
            continue
        if decision == "regression_candidate" and sha not in regression_shas:
            excluded["regression_review_pending"] += 1
            continue
        if row["rows"]:
            w, h = row["dimensions"]
            if row["orientation"] in (5, 6, 7, 8):
                w, h = h, w
            bad = None
            for _, x, y, width, height in row["rows"]:
                if not (
                    -LEGACY_EDGE_TOLERANCE <= x - width / 2 <= x + width / 2 <= 1 + LEGACY_EDGE_TOLERANCE
                    and -LEGACY_EDGE_TOLERANCE <= y - height / 2 <= y + height / 2 <= 1 + LEGACY_EDGE_TOLERANCE
                ):
                    bad = "legacy_box_out_of_bounds"
                    break
                try:
                    check_training_box(width * w, height * h, (w, h))
                except BoxGeometryError as err:
                    bad = err.reason or "legacy_box_invalid"
                    break
            if bad:
                excluded[bad] += 1
                continue
        group_id = json.dumps(row["camera_day_from_filename"]) if row["camera_day_from_filename"] else sha
        stem = Path(row["image"]).stem.casefold()
        event = tuple(row["camera_day_from_filename"]) if row["camera_day_from_filename"] else None
        raw_class_keys = [keys[int(r[0])] for r in row["rows"]]
        if canonical_rules is not None and raw_class_keys:
            resolved_keys = set()
            for sp, g, a in raw_class_keys:
                canon_tuple, _ = canonical_rules.resolve_class_tuple(sp, g, a, source_name=row["image"])
                if canon_tuple is not None:
                    resolved_keys.add(canon_tuple)
            if not resolved_keys:
                excluded["excluded_non_target_species"] += 1
                continue
            class_key_set = resolved_keys
        else:
            class_key_set = set(raw_class_keys)
        legacy[sha] = {
            "group_id": group_id,
            "stem": stem,
            "event": event,
            "class_keys": class_key_set,
            "is_training_candidate": decision == "training_candidate",
        }
    return legacy, overlaps, excluded


def deduplicate_and_partition(
    resources,
    archive_filenames,
    legacy,
    photo_overlaps=None,
    *,
    capture_links_path=None,
    photo_identity_dir=None,
    dedup_legacy_overlap=True,
    max_test_ratio=DEFAULT_MAX_TEST_RATIO,
    excluded_stream=None,
):
    """Deduplicate identical archive pictures, optionally drop legacy-covered duplicates, and 90/10 split."""
    counts = Counter()
    photo_overlaps = photo_overlaps or {}

    photo_members, display_groups = {}, {}
    if photo_identity_dir is not None:
        photo_members, display_groups = photo_identity_groups(
            photo_identity_dir / "receipt.json",
            photo_identity_dir / "photo-display-identity-groups.jsonl.gz",
        )
    _, capture_groups = capture_link_groups(
        capture_links_path, photo_members=photo_members, display_groups=display_groups,
    )

    legacy_shas = set(legacy.keys())
    legacy_stems = {info["stem"] for info in legacy.values() if info["stem"]}
    legacy_display_ids = {display_groups[sha] for sha in legacy_shas if sha in display_groups}

    # Step 1: Drop archive photos already covered by an included clean legacy photo
    # (prevents storing duplicate copies and avoids conflicting legacy vs new species names on the same image).
    filtered = {}
    for res_id, row in sorted(resources.items()):
        kind, uid = res_id
        rkey = resource_key(kind, uid)
        sha = row["media_sha256"]
        _, stem = archive_filenames[res_id]
        if kind == "PHOTO" and dedup_legacy_overlap:
            if sha in legacy_shas:
                counts["PHOTO:dedup_exact_legacy_sha"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": rkey, "frame_id": None, "status": "dedup_exact_legacy_sha"})
                continue
            if sha in display_groups and display_groups[sha] in legacy_display_ids:
                counts["PHOTO:dedup_exact_legacy_display"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": rkey, "frame_id": None, "status": "dedup_exact_legacy_display"})
                continue
            if stem and stem in legacy_stems:
                counts["PHOTO:dedup_legacy_filename_overlap"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": rkey, "frame_id": None, "status": "dedup_legacy_filename_overlap"})
                continue
        filtered[res_id] = row

    # Step 2: Deduplicate identical archive photos/frames.
    # If multiple uploads of the exact same picture agree on species/gender/age multiset AND box overlap (IoU>=0.50),
    # keep the latest identification deterministically; only exclude genuine class/location conflicts.
    by_picture = defaultdict(list)
    for res_id, row in sorted(filtered.items()):
        kind, _ = res_id
        sha = row["media_sha256"]
        pic_id = display_groups.get(sha, sha) if kind == "PHOTO" else sha
        ident_at = row.get("_identified_at", "")
        for idx, frame in enumerate(row["frames"]):
            by_picture[(pic_id, frame["frame_id"])].append((res_id, ident_at, frame, frame_signature(frame)))

    kept_frames = defaultdict(list)
    for (pic_id, fid), entries in sorted(by_picture.items()):
        sigs = {json.dumps(sig, ensure_ascii=False) for _, _, _, sig in entries}
        # Prefer latest identifiedAt, then deterministic resource_id
        ordered = sorted(entries, key=lambda e: (e[1], e[0]), reverse=True)
        winner_res_id, _, winner_frame, _ = ordered[0]
        if len(sigs) == 1:
            kept_frames[winner_res_id].append(winner_frame)
            for (kind, uid), _, _, _ in ordered[1:]:
                counts[f"{kind}:dedup:exact_archive_duplicate"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": resource_key(kind, uid), "frame_id": fid,
                                           "status": "exact_archive_duplicate"})
        elif all(frames_have_consistent_labels(winner_frame, fr) for _, _, fr, _ in ordered[1:]):
            kept_frames[winner_res_id].append(winner_frame)
            for (kind, uid), _, _, _ in ordered[1:]:
                counts[f"{kind}:dedup:consistent_label_duplicate"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": resource_key(kind, uid), "frame_id": fid,
                                           "status": "consistent_label_duplicate"})
        else:
            for (kind, uid), _, _, _ in entries:
                counts[f"{kind}:excluded:same_picture_conflicting_labels"] += 1
                if excluded_stream:
                    emit(excluded_stream, {"resource_key": resource_key(kind, uid), "frame_id": fid,
                                           "status": "same_picture_conflicting_labels"})

    clean_archive = {}
    for res_id, frames in sorted(kept_frames.items()):
        row = {k: v for k, v in filtered[res_id].items() if not k.startswith("_")}
        row["frames"] = sorted(frames, key=lambda f: -1 if f["frame_id"] is None else f["frame_id"])
        clean_archive[res_id] = row

    # Step 3: Build connected capture/identity groups across legacy + archive for leak-free 90/10 split.
    graph = ConnectedGroups()
    group_counts = defaultdict(Counter)
    group_classes = defaultdict(Counter)
    locked = set()

    def member_identities(sha, stem, event):
        yield "content", sha
        if sha in display_groups:
            yield "display", display_groups[sha]
        if sha in capture_groups:
            yield "capture_link", capture_groups[sha]
        if stem:
            yield "filename", stem
        if event:
            yield "camera_day", event

    legacy_node_by_sha = {}
    for sha, info in sorted(legacy.items()):
        node = ("legacy", info["group_id"])
        legacy_node_by_sha[sha] = node
        graph.add(node, member_identities(sha, info["stem"], info["event"]))
        group_counts[node]["legacy"] += 1
        group_classes[node].update(info["class_keys"])
        if not info["is_training_candidate"]:
            locked.add(node)

    legacy_names_and_days = {
        ident for ident in graph.owners if ident[0] in ("filename", "camera_day")
    }

    overlap_blocked_capture_groups = set()
    for row in photo_overlaps.values():
        if "train" in row.get("exact_legacy_splits", ()) or "train" in row.get("same_name_legacy_splits", ()):
            cg = capture_groups.get(row["media_sha256"])
            if cg:
                overlap_blocked_capture_groups.add(cg)

    archive_node_by_id = {}
    total_archive_photos = 0
    total_archive_videos = 0
    for res_id, row in sorted(clean_archive.items()):
        kind, uid = res_id
        rkey = resource_key(kind, uid)
        sha = row["media_sha256"]
        _, stem = archive_filenames[res_id]
        event = photo_keys({"image": stem + ".jpg"})[1] if stem else None
        # Archive photos group by camera+day (prevents burst-shot leakage between train and test);
        # each video stays intact as one capture group.
        node = ("archive", row["group_id"])
        archive_node_by_id[res_id] = node
        idents = [
            i for i in member_identities(sha, stem, event)
            if i[0] not in ("filename", "camera_day") or i in legacy_names_and_days
        ]
        graph.add(node, idents)
        cohort_name = "archive_photo" if kind == "PHOTO" else "archive_video"
        n_frames = len(row["frames"])
        group_counts[node][cohort_name] += n_frames
        if kind == "PHOTO":
            total_archive_photos += n_frames
        else:
            total_archive_videos += n_frames
        for frame in row["frames"]:
            group_classes[node].update(small_classes(frame))
        overlap = photo_overlaps.get(rkey)
        if overlap and ("train" in overlap.get("exact_legacy_splits", ())
                        or "train" in overlap.get("same_name_legacy_splits", ())):
            locked.add(node)
        if capture_groups.get(sha) in overlap_blocked_capture_groups:
            locked.add(node)

    merged_counts = defaultdict(Counter)
    merged_classes = defaultdict(Counter)
    for node in group_counts:
        root = graph.root(node)
        merged_counts[root].update(group_counts[node])
        merged_classes[root].update(group_classes[node])

    blocked = {graph.root(node) for node in locked}
    # Groups spanning legacy and archive stay in train to avoid any cross-library leakage.
    linked_legacy_archive = {
        root for root, cnt in merged_counts.items()
        if "legacy" in cnt and ("archive_photo" in cnt or "archive_video" in cnt)
    }
    blocked.update(linked_legacy_archive)
    # Assign each non-blocked group to its dominant cohort (legacy / archive_photo / archive_video).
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
    legacy_budget = len(legacy) // 10
    video_budget = total_archive_videos // 10
    photo_budget = max(0, budget - legacy_budget - video_budget)
    budgets = {"legacy": legacy_budget, "archive_photo": photo_budget, "archive_video": video_budget}
    # If one archive cohort has zero eligible groups (e.g. small fixture), fall back to combined archive budget.
    present_cohorts = set(cohorts.values())
    if not (present_cohorts >= {"archive_photo", "archive_video"}):
        cohorts = {root: ("legacy" if c == "legacy" else "archive") for root, c in cohorts.items()}
        budgets = {"legacy": legacy_budget, "archive": max(0, budget - legacy_budget)}

    selected, report = choose_test_groups(
        groups, {}, 0, blocked, cohorts=cohorts, cohort_budgets=budgets, max_test_ratio=max_test_ratio,
    )

    accepted_archive = []
    archive_split_counts = Counter()
    approved_classes = {}
    for res_id, row in sorted(clean_archive.items()):
        root = graph.root(archive_node_by_id[res_id])
        split = "test" if root in selected else "train"
        out_row = dict(row)
        out_row["split"] = split
        out_row["group_id"] = json.dumps(root, ensure_ascii=False)
        if split != "train":
            out_row["exposure_evidence"] = (
                "Verified independent archive capture group with no exact or filename match to historical train."
            )
        accepted_archive.append(out_row)
        archive_split_counts[f"{split}:{row['type']}"] += len(row["frames"])
        for frame in row["frames"]:
            for box in frame["boxes"]:
                ck = (box["species"], box["gender"], box["age"], box["species_id"])
                approved_classes[ck] = {
                    "species_id": box["species_id"],
                    "species": box["species"],
                    "gender": box["gender"],
                    "age": box["age"],
                }

    legacy_holdout = []
    for sha, info in sorted(legacy.items()):
        root = graph.root(legacy_node_by_sha[sha])
        if root in selected:
            if not info["is_training_candidate"]:
                raise ValueError(f"Non-training legacy sample selected into holdout: {sha}")
            legacy_holdout.append({
                "sha256": sha,
                "legacy_group_id": info["group_id"],
                "capture_group": json.dumps(root, ensure_ascii=False),
                "exposure_evidence": "Retrospectively held out from historical training inputs",
            })

    return (
        accepted_archive,
        [approved_classes[k] for k in sorted(approved_classes)],
        legacy_holdout,
        archive_split_counts,
        counts,
        report,
    )


def build_plan(args, output):
    canonical_config = getattr(args, "canonical_config", None)
    canonical_rules = (
        load_canonical_rules(canonical_config)
        if canonical_config is not None and not getattr(args, "no_canonical_species", False)
        else None
    )
    video_refs = load_video_frame_references(args.decoded, args.prefix, args.segment)
    legacy, photo_overlaps, legacy_excluded = load_legacy_candidates(
        args.legacy_partitions, args.legacy_registry, args.legacy_test,
        canonical_rules=canonical_rules,
    )
    excluded_media_shas = set()
    corrupted_path = getattr(args, "exclude_media_sha_json", None)
    if corrupted_path is not None:
        raw_corrupted = json.loads(corrupted_path.read_bytes())
        if isinstance(raw_corrupted, dict):
            excluded_media_shas.update(raw_corrupted.keys())
        elif isinstance(raw_corrupted, list):
            excluded_media_shas.update(raw_corrupted)

    dispositions_path = output / "review-dispositions.jsonl.gz"
    with gzip.open(dispositions_path, "xt", encoding="utf-8", compresslevel=1) as excluded_stream:
        resources, archive_filenames, scan_counts, source_run = scan_archive_deterministic(
            args.archive,
            video_refs,
            video_interval_ms=args.video_interval_ms,
            excluded_media_shas=excluded_media_shas,
            canonical_rules=canonical_rules,
            excluded_stream=excluded_stream,
        )
        (
            accepted_archive,
            approved_classes,
            legacy_holdout,
            archive_split_counts,
            dedup_counts,
            partition_report,
        ) = deduplicate_and_partition(
            resources,
            archive_filenames,
            legacy,
            photo_overlaps=photo_overlaps,
            capture_links_path=args.capture_links,
            photo_identity_dir=args.photo_identity,
            dedup_legacy_overlap=not args.keep_legacy_filename_overlap,
            max_test_ratio=getattr(args, "max_test_ratio", DEFAULT_MAX_TEST_RATIO),
            excluded_stream=excluded_stream,
        )

    accepted_path = output / "accepted-archive.jsonl"
    with accepted_path.open("x", encoding="utf-8") as stream:
        for row in accepted_archive:
            emit(stream, row)

    approved_classes_path = output / "approved-classes.json"
    with approved_classes_path.open("x", encoding="utf-8") as stream:
        json.dump(approved_classes, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    legacy_holdout_path = output / "legacy-holdout.jsonl"
    with legacy_holdout_path.open("x", encoding="utf-8") as stream:
        for row in legacy_holdout:
            emit(stream, row)

    files = {
        accepted_path.name: checksum(accepted_path),
        approved_classes_path.name: checksum(approved_classes_path),
        dispositions_path.name: checksum(dispositions_path),
    }
    receipt = {
        "status": "full_archive_reviews_collected",
        "plan_mode": "deterministic_no_detector",
        "at": now(),
        "source_run": source_run,
        "split_policy": "mixed_legacy_archive_train_test",
        "video_interval_ms": args.video_interval_ms,
        "species_aliases_enabled": canonical_rules is not None,
        "canonical_taxonomy_version": canonical_rules.version if canonical_rules is not None else None,
        "detector_screening_enabled": False,
        "dedup_legacy_overlap": not args.keep_legacy_filename_overlap,
        "counts": dict(archive_split_counts),
        "legacy_total_clean": len(legacy),
        "legacy_test_images": len(legacy_holdout),
        "legacy_train_images": len(legacy) - len(legacy_holdout),
        "legacy_holdout_sha256": checksum(legacy_holdout_path),
        "legacy_test_historical_training_exposure": True,
        "legacy_excluded_counts": dict(legacy_excluded),
        "archive_scan_counts": dict(scan_counts),
        "archive_dedup_counts": dict(dedup_counts),
        "partition": {k: v for k, v in partition_report.items() if k != "class_counts"},
        "files": files,
    }
    write_json(output / "receipt.json", receipt)
    write_json(output / "class-split-summary.json", partition_report["class_counts"])
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--legacy-registry", type=Path, required=True)
    parser.add_argument("--legacy-partitions", type=Path, required=True)
    parser.add_argument("--legacy-test", type=Path, required=True)
    parser.add_argument("--decoded", type=Path, help="Verified decoded-frame-review-evidence directory")
    parser.add_argument("--prefix", type=Path, action="append", default=[])
    parser.add_argument("--segment", type=Path, action="append", default=[])
    parser.add_argument("--capture-links", type=Path)
    parser.add_argument("--photo-identity", type=Path)
    parser.add_argument("--video-interval-ms", type=int, default=DEFAULT_VIDEO_INTERVAL_MS,
                        help="Minimum interval between kept video frames in ms (default 1000 = 1 FPS; 0 disables)")
    parser.add_argument("--keep-legacy-filename-overlap", action="store_true",
                        help="Keep archive photos even when their filename matches an included legacy photo")
    parser.add_argument("--exclude-media-sha-json", type=Path,
                        help="Optional JSON object or list of corrupted/unreadable media SHA256 digests to exclude")
    parser.add_argument("--max-test-ratio", type=float, default=DEFAULT_MAX_TEST_RATIO,
                        help="Per-class hard cap on test image share (default 0.20; oversized groups stay in train)")
    parser.add_argument("--canonical-config", type=Path, default=DEFAULT_CANONICAL_CONFIG,
                        help="Species 2000 canonical species mapping JSON (default: process_data/pbiomon_species_canonical.json)")
    parser.add_argument("--no-canonical-species", action="store_true",
                        help="Disable Species 2000 canonical normalization and keep raw species names")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as tmp:
        stage = Path(tmp)
        receipt = build_plan(args, stage)
        stage.rename(args.out)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
