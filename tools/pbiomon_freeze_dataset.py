#!/usr/bin/env python3
"""Freeze reviewed archive and legacy samples into a shared YOLO comparison dataset."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageOps

from pbiomon_classes import AGES, GENDERS, identification_items_absent, load_registry, missing_trait, normalize_trait
from pbiomon_legacy_partitions import emit, records
from pbiomon_stage_legacy import (
    check_cache, image_path as cached_image, link_cached_image_with_fingerprint, load_verified_cache, media_key,
)
from pbiomon_sync import digest, resource_key
from pbiomon_train import (
    TRAIN_IMAGE_SIZE, check_file, checksum, compact_training_video_settings, local_child, write_json,
)


SPLITS = ("train", "val", "test")
MIN_TRAIN_BOX_SIDE = 4
MAX_TRAIN_BOX_ASPECT = 20
LEGACY_EDGE_TOLERANCE = 1e-6
VIDEO_CLOCK_FIELDS = {
    "first_decoded_frame": "relative_first_decode_us",
    "container_start": "relative_container_us",
}
VIDEO_TIMING_REPORTS = {
    "annotation_reference_review_index_checked": (
        "decoded-frame-review-evidence.jsonl.gz",
        ("frame_id", "raw_source_times_ms", "relative_to_first_decode_us", "relative_to_container_us",
         "coded_width", "coded_height"),
    ),
    "actual_frame_end_clock_replays_completed": (
        "frame-end-review-evidence.jsonl.gz",
        ("frame_id", "source_ts_ms", "relative_pts_us", "frame_duration_us", "frame_end_us", "abs_error_us"),
    ),
}


def evidence(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing review evidence")
    return value


def index(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid zero-based index: {value}")
    return value


def version(path_root, review):
    kind, uid = review["type"], review["resource_id"]
    if kind not in ("PHOTO", "VIDEO") or not isinstance(uid, str) or not uid:
        raise ValueError("Invalid archive resource identity")
    key = resource_key(kind, uid)
    revision = review["bundle_sha256"]
    if not isinstance(revision, str) or len(revision) != 64 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid immutable bundle digest")
    relative = Path("raw/annotations") / kind / key[:2] / key / (revision + ".json")
    bundle_path = local_child(path_root, relative)
    bundle = json.loads(bundle_path.read_bytes())
    resource, media = bundle["resource"], bundle["file"]
    if (
        digest(bundle) != revision or bundle["schemaVersion"] != 1
        or resource["resourceType"] != kind or resource["resourceId"] != uid
        or media["status"] != "done" or media["sha256"] != review["media_sha256"]
    ):
        raise ValueError(f"Approval no longer matches source media and annotation: {key}")
    source = local_child(path_root, media["path"])
    annotations = {row["speciesId"]: row for row in bundle["annotations"]}
    provenance = {row["speciesId"]: row["annotationHash"] for row in bundle["provenance"]}
    if (
        len(annotations) != len(bundle["annotations"]) or len(provenance) != len(bundle["provenance"])
        or annotations.keys() != provenance.keys()
        or any(digest(a) != provenance[k] for k, a in annotations.items())
    ):
        raise ValueError(f"Annotation versions do not match their source receipts: {key}")
    return key, relative, bundle_path, source, bundle, annotations, provenance


class BoxGeometryError(ValueError):
    def __init__(self, message, reason="invalid_box_geometry"):
        super().__init__(message)
        self.reason = reason


def check_box(corners, size):
    if not isinstance(corners, (list, tuple)) or len(corners) != 4:
        raise BoxGeometryError("Approved box needs four corner coordinates")
    left, top, right, bottom = corners
    width, height = size
    if not (
        all(type(value) in (int, float) for value in corners)
        and 0 <= left < right <= width and 0 <= top < bottom <= height
    ):
        raise BoxGeometryError("Approved box is outside its reference image or has no area")
    return left, top, right, bottom


def check_training_box(width, height, display_size):
    if not (math.isfinite(width) and math.isfinite(height) and min(width, height) > 0):
        raise BoxGeometryError("Training box has invalid dimensions")
    scale = TRAIN_IMAGE_SIZE / max(display_size)
    short, long = sorted((width*scale, height*scale))
    if short < MIN_TRAIN_BOX_SIDE:
        raise BoxGeometryError(f"Box short side is {short:.3f} px at {TRAIN_IMAGE_SIZE} input", "box_too_small")
    if long > MAX_TRAIN_BOX_ASPECT * short:
        raise BoxGeometryError(f"Box aspect ratio is {long/short:.3f}:1", "box_aspect_ratio")


def box_pixels(raw, space, display_size, photo_geometry=None):
    """Convert a source box using a coordinate space confirmed in its review."""
    if space not in ("display_pixels", "raw_pixels", "raw_65536", "canvas_600x440") or raw is None:
        raise ValueError("Each box needs resolved pixels or a confirmed source coordinate space")
    left, top, width, height = (raw.get(key) for key in ("left", "top", "width", "height"))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (left, top, width, height)):
        raise BoxGeometryError("Source box has missing or invalid coordinates")
    corners = left, top, left + width, top + height
    if space == "display_pixels":
        return check_box(corners, display_size)

    if photo_geometry is None:
        raise ValueError("Raw-image coordinates require verified photo geometry")
    raw_width, raw_height, orientation = photo_geometry
    expected = (raw_height, raw_width) if orientation in (5, 6, 7, 8) else (raw_width, raw_height)
    if tuple(display_size) != expected:
        raise ValueError("Reviewed display dimensions disagree with the photo orientation")
    if space == "canvas_600x440":
        if raw.get("coordinateSpace") != "canvas" and (raw.get("isAI") or raw.get("coordinateSpace") == "source"):
            raise ValueError("Source box conflicts with the legacy canvas rule")
        left, top, right, bottom = check_box(corners, (600, 440))
        w, h = display_size
        dw, dh = min(600, 440*w/h), min(440, 600*h/w)
        dx, dy = (600-dw)/2, (440-dh)/2
        if left < dx or top < dy or right > dx+dw or bottom > dy+dh:
            raise BoxGeometryError("Canvas box crosses the displayed photo boundary")
        # Clamp roundoff only after checking that the box is inside the displayed photo.
        pixels = (
            (left-dx)/dw*w, (top-dy)/dh*h,
            min((right-dx)/dw, 1)*w, min((bottom-dy)/dh, 1)*h,
        )
        return check_box(pixels, display_size)
    ref_width, ref_height = (65536, 65536) if space == "raw_65536" else (raw_width, raw_height)
    left, top, right, bottom = check_box(corners, (ref_width, ref_height))
    x1, y1, x2, y2 = left/ref_width, top/ref_height, right/ref_width, bottom/ref_height
    # Match the transformations applied to the pixels by ImageOps.exif_transpose.
    oriented = {
        0: (x1, y1, x2, y2),
        1: (x1, y1, x2, y2),
        2: (1-x2, y1, 1-x1, y2),
        3: (1-x2, 1-y2, 1-x1, 1-y1),
        4: (x1, 1-y2, x2, 1-y1),
        5: (y1, x1, y2, x2),
        6: (1-y2, x1, 1-y1, x2),
        7: (1-y2, 1-x2, 1-y1, 1-x1),
        8: (y1, 1-x2, y2, 1-x1),
    }
    if orientation not in oriented:
        raise ValueError(f"Unsupported EXIF orientation: {orientation}")
    w, h = display_size
    return check_box(tuple(value * size for value, size in zip(oriented[orientation], (w, h, w, h))), display_size)


def reviewed_traits(box, source_box, items):
    attribute_index = box.get("attribute_index")
    association = box.get("association_evidence")
    independent_item = "attribute_index" in box and attribute_index is None
    source_link = source_box is not None and "attributeIndex" in source_box
    no_source_items = source_box is not None and not source_link and identification_items_absent(items)
    item = None
    if source_link and not independent_item:
        source_index = index(source_box["attributeIndex"])
        if not isinstance(items, list) or source_index >= len(items):
            raise ValueError("API attributeIndex is outside the source identification items")
        attribute_index = index(box.get("attribute_index", source_index))
        if attribute_index != source_index:
            raise ValueError("Reviewed attribute index disagrees with the API attributeIndex")
        if association is None:
            association = "finalIdentification.boxes[].attributeIndex"
    if attribute_index is not None:
        number = index(attribute_index)
        if not isinstance(items, list) or number >= len(items):
            raise ValueError("Reviewed attribute index is outside the source identification items")
        item = items[number]
        if not isinstance(item, dict):
            raise ValueError("Linked identification item must be an object")
    elif no_source_items and association is None:
        item = {}
        association = "source_has_no_identification_items"
    elif not independent_item:
        raise ValueError("Missing reviewed attribute index")
    evidence(association)
    traits = []
    for field, categories in (("gender", GENDERS), ("age", AGES)):
        value = box.get(field)
        if item is not None:
            expected = normalize_trait(item.get(field), categories)
            trait = expected if missing_trait(value) else normalize_trait(value, categories)
            if trait != expected:
                raise ValueError("Reviewed gender/age disagrees with the linked identification item")
        else:
            trait = normalize_trait(value, categories)
        if trait is None:
            raise ValueError(f"Unsupported reviewed {field} for a small-class label")
        traits.append(trait)
    gender, age = traits
    return gender, age, attribute_index, association


def reviewed_boxes(frame, annotations, class_ids, registry, photo_geometry=None, *, training=False):
    if frame["complete"] is not True or not frame["boxes"]:
        raise ValueError("The review must cover all targets in the frame")
    evidence(frame["review_evidence"])
    w, h = frame["display_size"]
    if type(w) is not int or type(h) is not int or min(w, h) < 10:
        raise ValueError("Invalid reviewed display dimensions")
    frame_id = frame["frame_id"]
    expected = {
        (species, number)
        for species, row in annotations.items()
        for number, raw in enumerate(row["finalIdentification"]["boxes"])
        if frame_id is None or raw["frameId"] == frame_id
    }
    seen = set()
    species_seen = set()
    labels = []
    resolved_boxes = []
    for box in frame["boxes"]:
        species_id = box["species_id"]
        original = annotations[species_id]["finalIdentification"]
        species_seen.add(species_id)
        number = box["box_index"]
        source_box = None
        if number is not None:
            identity = (species_id, index(number))
            if identity not in expected or identity in seen:
                raise ValueError(f"Repeated or off-frame source box: {identity}")
            source_box = original["boxes"][number]
            seen.add(identity)
        evidence(box["coordinate_evidence"])
        pixels = box.get("xyxy")
        if pixels is None:
            pixels = box_pixels(source_box, box.get("coordinate_space"), (w, h), photo_geometry)
        x1, y1, x2, y2 = check_box(pixels, (w, h))
        if training:
            check_training_box(x2-x1, y2-y1, (w, h))
        gender, age, attribute_index, association = reviewed_traits(box, source_box, original.get("attributes"))
        code = class_ids[box["species"], gender, age]
        registered_ids = registry[code].get("species_ids")
        if registered_ids and species_id not in registered_ids:
            raise ValueError("Approved species is outside the frozen class registration")
        resolved_boxes.append({
            **box, "gender": gender, "age": age, "attribute_index": attribute_index,
            "association_evidence": association, "xyxy": (x1, y1, x2, y2),
        })
        labels.append((code, (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h))
    if seen != expected or (frame_id is None and species_seen != annotations.keys()):
        raise ValueError("Reviewed boxes do not cover the archived targets")
    return labels, {**frame, "boxes": resolved_boxes}


def decoded_time(value):
    try:
        time = Decimal(value)
    except (InvalidOperation, TypeError):
        return None
    return time if time.is_finite() else None


def probe_video_offsets(source, frames, time_basis):
    """Read optional decoder times for the requested display frame IDs."""
    entries = "frame=best_effort_timestamp_time"
    if time_basis == "container_start":
        entries += ":format=start_time"
    elif time_basis == "frame_end":
        entries += ",duration_time,pkt_duration_time"
    elif time_basis != "first_decoded_frame":
        raise ValueError(f"Unsupported video time basis: {time_basis}")
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", entries, "-of", "json", str(source),
    ], check=True, capture_output=True, text=True)
    if probe.stderr:
        raise ValueError(f"Video frame probe reported a decoding error: {source.name}")
    timing = json.loads(probe.stdout)
    times = timing.get("frames", [])
    if not times:
        raise ValueError(f"No decoded video frames: {source.name}")
    timestamp = (timing.get("format", {}).get("start_time") if time_basis == "container_start"
                 else times[0].get("best_effort_timestamp_time"))
    start = decoded_time(timestamp)
    offsets = {}
    for frame in frames:
        n = index(frame["frame_id"])
        if n >= len(times):
            raise ValueError(f"Reviewed frame is outside the decoded video: {n}")
        decoded = times[n]
        pts = decoded_time(decoded.get("best_effort_timestamp_time"))
        if pts is None or start is None:
            offsets[n] = None
            continue
        offset = pts - start
        if time_basis == "frame_end":
            duration = decoded.get("duration_time")
            if duration in (None, "N/A"):
                duration = decoded.get("pkt_duration_time")
            interval = decoded_time(duration)
            if interval is None or interval <= 0:
                offsets[n] = None
                continue
            offset += interval
        offsets[n] = str(offset * 1000)
    return offsets


def video_frames(source, frames, work, *, time_basis="first_decoded_frame", verified_offsets=None):
    offsets = probe_video_offsets(source, frames, time_basis) if verified_offsets is None else verified_offsets
    if offsets.keys() != {index(frame["frame_id"]) for frame in frames}:
        raise ValueError("Video timing offsets do not cover the approved frame IDs")
    expr_path = work / "frames.filter"
    expr_path.write_text("select=" + "+".join(f"eq(n\\,{n})" for n in sorted(offsets)), encoding="ascii")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source), "-map", "0:v:0",
        "-filter_script:v", str(expr_path), "-vsync", "0", "-q:v", "2", "-start_number", "0",
        str(work / "frame-%08d.jpg"),
    ], check=True)
    images = sorted(work.glob("frame-*.jpg"))
    if len(images) != len(offsets):
        raise ValueError("Decoded frame count does not match the reviewed frame list")
    return dict(zip(sorted(offsets), images)), offsets


def verified_video_timing(roots, plans):
    """Reuse measured decoder times by media, annotation and display frame ID."""
    requested = {
        (plan["resource_id"], plan["media_sha256"], plan["bundle_sha256"],
         plan.get("video_time_basis", "first_decoded_frame")):
        {index(frame["frame_id"]) for frame in plan["frames"]}
        for plan in plans if plan["type"] == "VIDEO"
    }
    files, verified = {}, {}
    for number, root in enumerate(roots, 1):
        root = root.resolve()
        receipt_path = local_child(root, "receipt.json")
        raw = receipt_path.read_bytes()
        receipt_sha = hashlib.sha256(raw).hexdigest()
        receipt = json.loads(raw)
        report = VIDEO_TIMING_REPORTS.get(receipt.get("status"))
        if report is None or tuple(receipt.get("frame_fields", ())) != report[1]:
            raise ValueError(f"Unsupported verified video timing report: {root}")
        name, columns = report
        manifest_sha = receipt["files"][name]
        manifest = check_file(local_child(root, name), manifest_sha)
        files[f"video_timing_receipt_{number}"] = (receipt_path, receipt_sha)
        files[f"video_timing_index_{number}"] = (manifest, manifest_sha)
        frame_end = receipt["status"] == "actual_frame_end_clock_replays_completed"
        bases = ("frame_end",) if frame_end else tuple(VIDEO_CLOCK_FIELDS)
        for row in records(manifest):
            header = row["approval_header"]
            resource_id = header["resource_id"]
            identity = resource_id, header["media_sha256"], header["bundle_sha256"]
            for basis in bases:
                key = (*identity, basis)
                targets = requested.get(key)
                if not targets:
                    continue
                if header["type"] != "VIDEO" or row["resource_key"] != resource_key("VIDEO", resource_id):
                    raise ValueError(f"Invalid verified timing resource: {resource_id}")
                offsets = {}
                for frame in row["frames"]:
                    if len(frame) != len(columns):
                        raise ValueError(f"Malformed verified timing frame: {resource_id}")
                    frame_id = index(frame[0])
                    if frame_id not in targets:
                        continue
                    if frame_id in offsets:
                        raise ValueError(f"Repeated frame in verified timing: {resource_id} frame {frame_id}")
                    actual_us = frame[4] if frame_end else frame[2 if basis == "first_decoded_frame" else 3]
                    offsets[frame_id] = str(Decimal(actual_us)/1000) if type(actual_us) is int else None
                if offsets.keys() == targets:
                    if key in verified:
                        raise ValueError(f"Repeated verified timing for video {resource_id}")
                    verified[key] = (receipt_sha, offsets)
    return files, verified


def verified_prefix_inputs(root):
    root = root.resolve()
    return {
        "video_prefix_receipt": root.parent / "receipt.json",
        "video_prefix_timing": root.parent / "strict-prefix-evidence.jsonl.gz",
        "video_prefix_header": root.parent / "prefix-header-and-evaluation-proof.json",
        "video_prefix_export_receipt": root / "receipt.json",
        "video_prefix_frame_index": root / "coded-frame-review-index.jsonl.gz",
    }


def verified_prefix_index(inputs):
    receipt_path = inputs["video_prefix_receipt"]
    receipt = json.loads(receipt_path.read_bytes())
    header = json.loads(inputs["video_prefix_header"].read_bytes())
    export = json.loads(inputs["video_prefix_export_receipt"].read_bytes())
    receipt_sha = checksum(receipt_path)
    if (
        receipt["status"] != "corrupt_video_prefix_feasibility_checked"
        or header["status"] != "prefix_visual_header_and_eval_references_rechecked"
        or export["status"] != "strict_prefix_candidate_jpeg_export_checked"
        or header["prefix_evidence_receipt_sha256"] != receipt_sha
        or export["prefix_evidence_receipt_sha256"] != receipt_sha
    ):
        raise ValueError("Verified video prefix receipts do not match")
    timing = inputs["video_prefix_timing"]
    frame_index = inputs["video_prefix_frame_index"]
    check_file(timing, receipt["files"][timing.name])
    check_file(frame_index, export["files"][frame_index.name])
    root = frame_index.parent.resolve()
    unrotated = set()
    for row in header["format_rows"]:
        streams = row["streams"]
        if row["header_outcome"] == "clean_header_read" and len(streams) == 1:
            stream = streams[0]
            if stream["rotation_tag"] in (None, 0, "0") and stream["display_matrix_present"] is False:
                unrotated.add(media_key(row["media_sha256"]))

    timing_rows = {}
    for row in records(timing, compressed=True):
        limit = index(row["verified_clean_prefix_frames"])
        if not limit:
            continue
        sha = media_key(row["media_sha256"])
        for resource in row["resource_evidence"]:
            key = media_key(resource["resource_key"])
            bundle = media_key(resource["bundle_sha256"])
            if key != resource_key("VIDEO", resource["resource_id"]):
                raise ValueError("Invalid verified prefix resource identity")
            for frame in resource["frames"]:
                n = index(frame["frame_id"])
                identity = (sha, key, bundle, n)
                if n >= limit or identity in timing_rows:
                    raise ValueError("Invalid frame in verified prefix evidence")
                timing_rows[identity] = {
                    "size": [frame["coded_width"], frame["coded_height"]],
                    "picture_checksum": frame["ffmpeg_picture_checksum"],
                    "offsets": {basis: frame.get(field) for basis, field in VIDEO_CLOCK_FIELDS.items()},
                }

    results = defaultdict(dict)
    exported_frames = set()
    for row in records(frame_index, compressed=True):
        sha = media_key(row["media_sha256"])
        n = index(row["frame_id"])
        if sha not in unrotated:
            raise ValueError(f"Unverified display orientation for prefix media: {sha}")
        if (sha, n) in exported_frames or not row["source_references"]:
            raise ValueError(f"Repeated or unreferenced frame in verified prefix export: {sha} frame {n}")
        exported_frames.add((sha, n))
        jpeg = local_child(root, row["jpeg_path"])
        jpeg_sha = media_key(row["jpeg_sha256"])
        for ref in row["source_references"]:
            key = media_key(ref["resource_key"])
            bundle = media_key(ref["bundle_sha256"])
            item = timing_rows.get((sha, key, bundle, n))
            if (
                item is None or (key, bundle, n) in results[sha]
                or key != resource_key("VIDEO", ref["resource_id"])
                or row["coded_size"] != item["size"] or row["source_picture_checksum"] != item["picture_checksum"]
            ):
                raise ValueError(f"Verified prefix frame differs from its source evidence: {sha} frame {n}")
            results[sha][key, bundle, n] = {**item, "jpeg": jpeg, "jpeg_sha256": jpeg_sha}
    if (
        len(exported_frames) != export["verified_unique_candidate_images"]
        or sum(len(rows) for rows in results.values()) != export["verified_source_frame_refs"]
    ):
        raise ValueError("Verified prefix index counts differ from its export receipt")
    return results


def verified_segment_inputs(root):
    root = root.resolve()
    return {
        "video_segment_export_receipt": root / "receipt.json",
        "video_segment_frame_index": root / "later-frame-review-index.jsonl.gz",
        "video_segment_selection": root / "source-scan-selection.json",
        "video_segment_source_results": root / "source-segment-results.jsonl.gz",
    }


def verified_segment_index(inputs):
    export = json.loads(inputs["video_segment_export_receipt"].read_bytes())
    if export["status"] != "strict_idr_later_frame_images_verified":
        raise ValueError("Verified video segments need a completed frame export")
    selected_path = check_file(inputs["video_segment_selection"], export["source_scan_selection_sha256"])
    selection = json.loads(selected_path.read_bytes())
    if selection["status"] != "after_error_originals_pinned":
        raise ValueError("Invalid original source selection for verified video segments")
    frame_index = inputs["video_segment_frame_index"]
    check_file(frame_index, export["files"][frame_index.name])
    expected_results = export["source_segment_receipt_sha256"]
    timing_rows, source_results = {}, {}
    with gzip.open(inputs["video_segment_source_results"], "rb") as evidence_stream:
        for raw in evidence_stream:
            row = json.loads(raw)
            sha = media_key(row["media_sha256"])
            source_digest = hashlib.sha256(raw).hexdigest()
            if (
                sha in source_results or expected_results.get(sha) != source_digest
                or row["status"] != "strict_after_error_segments_verified"
                or row["all_packet_pts_match_display_order"] is not True
                or selection["audit_receipt_shas"].get(sha) != row["audit_failure_receipt_sha256"]
            ):
                raise ValueError(f"Invalid verified segment source receipt: {sha}")
            source_results[sha] = source_digest
            trials = {trial["anchor_frame"]: trial["trials"] for trial in row["trials"]}
            segments = {}
            boundary = index(row["first_strict_error_boundary"])
            for segment in row["verified_segments"]:
                anchor = index(segment["anchor_frame_id"])
                last = index(segment["last_verified_frame_id"])
                count = last - anchor + 1
                verified = any(
                    t["until_frame"] == last and t["strict_exit"] == 0 and t["returned_frames"] == count
                    and t["source_picture_checksums_match"] is True and t["verified"] is True
                    for t in trials.get(anchor, ())
                )
                if (
                    anchor < boundary or last < anchor or anchor not in row["true_idr_frames"] or anchor in segments
                    or segment["strict_decoded_frames"] != count or not verified
                ):
                    raise ValueError(f"Unverified IDR replay in {sha} at frame {anchor}")
                segments[anchor] = segment

            for resource in row["verified_source_resources"]:
                key, bundle = media_key(resource["resource_key"]), media_key(resource["bundle_sha256"])
                if key != resource_key("VIDEO", resource["resource_id"]):
                    raise ValueError("Invalid verified segment resource identity")
                for frame in resource["frames"]:
                    n = index(frame["frame_id"])
                    segment = segments.get(frame["verified_idr_anchor_frame_id"])
                    identity = (sha, key, bundle, n)
                    if (
                        segment is None or not segment["anchor_frame_id"] <= n <= segment["last_verified_frame_id"]
                        or n not in segment["requested_frames"] or identity in timing_rows
                    ):
                        raise ValueError(f"Frame is outside the verified IDR replay: {sha} frame {n}")
                    timing_rows[identity] = {
                        "size": [frame["coded_width"], frame["coded_height"]],
                        "picture_checksum": frame["ffmpeg_picture_checksum"], "packet_pts": frame["packet_pts"],
                        "offsets": {basis: frame.get(field) for basis, field in VIDEO_CLOCK_FIELDS.items()},
                        "segment": segment,
                    }
    if source_results != expected_results or len(source_results) != export["source_originals"]:
        raise ValueError("Missing or unexpected verified segment source receipts")

    root = frame_index.parent.resolve()
    results = defaultdict(dict)
    images = set()
    for row in records(frame_index, compressed=True):
        sha, n = media_key(row["media_sha256"]), index(row["frame_id"])
        if (sha, n) in images or not row["source_references"] or row["source_segment_result_sha256"] != source_results.get(sha):
            raise ValueError(f"Repeated or unreferenced frame in verified segment export: {sha} frame {n}")
        images.add((sha, n))
        jpeg, jpeg_sha = local_child(root, row["jpeg_path"]), media_key(row["jpeg_sha256"])
        for ref in row["source_references"]:
            header = ref["approval_header"]
            key, bundle = media_key(ref["resource_key"]), media_key(header["bundle_sha256"])
            item = timing_rows.get((sha, key, bundle, n))
            if (
                item is None or (key, bundle, n) in results[sha] or header["type"] != "VIDEO"
                or header["media_sha256"] != sha or key != resource_key("VIDEO", header["resource_id"])
                or row["decoded_coded_size"] != item["size"] or row["source_picture_checksum"] != item["picture_checksum"]
                or row["packet_pts"] != item["packet_pts"] or row["verified_seek_segment"] != item["segment"]
            ):
                raise ValueError(f"Verified segment frame differs from its source evidence: {sha} frame {n}")
            results[sha][key, bundle, n] = {
                **item, "jpeg": jpeg, "jpeg_sha256": jpeg_sha, "source_segment_receipt_sha256": source_results[sha],
            }
    if len(images) != export["reference_images"] or sum(len(rows) for rows in results.values()) != export["source_frame_references"]:
        raise ValueError("Verified segment index counts differ from its export receipt")
    return results


def staged_video_inputs(root):
    root = root.resolve()
    return {
        "staged_video_receipt": root / "receipt.json",
        "staged_video_frame_index": root / "frame-index.jsonl.gz",
    }


def staged_video_index(inputs, approvals_sha):
    receipt_path = inputs["staged_video_receipt"]
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["status"] != "archive_video_frames_staged"
            or receipt["archive_reviews_sha256"] != approvals_sha):
        raise ValueError("Staged video frames do not match the current approvals")
    manifest = inputs["staged_video_frame_index"]
    check_file(manifest, receipt["files"][manifest.name])
    receipt_sha = checksum(receipt_path)
    result = defaultdict(dict)
    for row in records(manifest):
        sha = media_key(row["media_sha256"])
        key = resource_key("VIDEO", row["resource_id"])
        identity = key, media_key(row["bundle_sha256"]), index(row["frame_id"])
        if identity in result[sha]:
            raise ValueError(f"Repeated staged video frame: {key} frame {identity[2]}")
        result[sha][identity] = {
            "size": row["display_size"], "jpeg": local_child(manifest.parent, row["jpeg_path"]),
            "jpeg_sha256": media_key(row["jpeg_sha256"]), "decoded_timestamp_ms": row["decoded_timestamp_ms"],
            "staged_video_receipt_sha256": receipt_sha, "offsets": {},
        }
    if sum(map(len, result.values())) != receipt["frame_count"]:
        raise ValueError("Staged video frame count does not match its receipt")
    return result


def copy_verified_video_frames(references, frames, work, key, bundle, time_basis):
    images, times, provenance = {}, {}, {}
    for frame in frames:
        n = index(frame["frame_id"])
        source = references.get((key, bundle, n))
        if source is None:
            raise ValueError(f"Reviewed frame is outside the verified frames or annotation revision: {key} frame {n}")
        actual = source["offsets"].get(time_basis)
        if source["size"] != list(frame["display_size"]):
            raise ValueError(f"Verified video dimensions disagree at frame {n}")
        target = work / f"verified-{n:08d}.jpg"
        shutil.copyfile(source["jpeg"], target)
        check_file(target, source["jpeg_sha256"])
        with Image.open(target) as image:
            if image.format != "JPEG" or image.size != tuple(source["size"]) or image.getexif().get(274, 1) not in (0, 1):
                raise ValueError(f"Verified video JPEG has unexpected display geometry at frame {n}")
            image.load()
        images[n] = target
        times[n] = str(Decimal(actual) / 1000) if type(actual) is int else None
        if "staged_video_receipt_sha256" in source:
            times[n] = source["decoded_timestamp_ms"]
            provenance[n] = {
                "video_frame_source": "archive_staged_verified_jpeg",
                "staged_jpeg_sha256": source["jpeg_sha256"],
                "staged_video_receipt_sha256": source["staged_video_receipt_sha256"],
            }
        elif "segment" in source:
            provenance[n] = {
                "video_frame_source": "verified_segment_jpeg",
                "verified_segment_jpeg_sha256": source["jpeg_sha256"],
                "verified_segment_picture_checksum": source["picture_checksum"],
                "verified_segment_idr_frame_id": source["segment"]["anchor_frame_id"],
                "verified_segment_receipt_sha256": source["source_segment_receipt_sha256"],
            }
        else:
            provenance[n] = {
                "video_frame_source": "verified_prefix_jpeg",
                "verified_prefix_jpeg_sha256": source["jpeg_sha256"],
                "verified_prefix_picture_checksum": source["picture_checksum"],
            }
    return images, times, provenance


def training_photo(source, path, size):
    with source.open("rb") as stream, Image.open(stream) as image:
        orientation = image.getexif().get(274, 1)
        if orientation == 1 and image.format == "JPEG" and image.mode == "RGB":
            if tuple(size) != image.size:
                raise ValueError(f"Reviewed dimensions disagree with the decoded photo: {source.name}")
            image.load()
            stream.seek(-2, os.SEEK_END)
            if stream.read() == b"\xff\xd9":
                shutil.copyfile(source, path)
                return
        display = ImageOps.exif_transpose(image)
        if tuple(size) != display.size:
            raise ValueError(f"Reviewed dimensions disagree with the decoded photo: {source.name}")
        display.convert("RGB").save(path, "JPEG", quality=95)


def training_frame_size(display_size):
    ratio = TRAIN_IMAGE_SIZE / max(display_size)
    return tuple(min(math.ceil(axis * ratio), TRAIN_IMAGE_SIZE) for axis in display_size)


def write_lossless_training_frame(source, target, display_size, stored_size):
    import cv2
    import numpy as np

    decoded = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape[:2][::-1] != display_size:
        raise ValueError(f"Training decoder disagrees with the reviewed frame size: {source.name}")
    if stored_size != display_size:
        decoded = cv2.resize(decoded, stored_size, interpolation=cv2.INTER_LINEAR)
    Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)).save(
        target, "WEBP", lossless=True, quality=75, method=4,
    )
    restored = cv2.imdecode(np.fromfile(target, dtype=np.uint8), cv2.IMREAD_COLOR)
    if not np.array_equal(restored, decoded):
        raise ValueError(f"Lossless WebP changed the training input pixels: {source.name}")


def prepared_training_index(receipt, manifest, approvals_sha):
    seal = json.loads(receipt.read_bytes())
    if (
        seal["status"] != "archive_training_media_staged"
        or seal["archive_reviews_sha256"] != approvals_sha
        or seal["settings"] != compact_training_video_settings()
    ):
        raise ValueError("Prepared training media has a different review or loader")
    check_file(manifest, seal["files"][manifest.name])
    root = manifest.parent.resolve()
    results = {}
    for row in records(manifest):
        kind = row["type"]
        key = resource_key(kind, row["resource_id"])
        frame = row["frame_id"]
        if (kind, frame) != ("PHOTO", None) and (kind != "VIDEO" or type(frame) is not int or frame < 0):
            raise ValueError("Prepared training media has an invalid source frame")
        token = key, media_key(row["bundle_sha256"]), media_key(row["media_sha256"]), frame
        origin, stored = tuple(row["display_size"]), tuple(row["stored_size"])
        if len(origin) != 2 or any(type(side) is not int or side < 10 for side in origin):
            raise ValueError("Prepared image is missing its original display geometry")
        fitted = training_frame_size(origin)
        if stored != (origin if min(fitted) < 10 else fitted) or token in results:
            raise ValueError("Prepared image geometry is invalid or repeated")
        file = local_child(root, row["webp_path"])
        if file.suffix != ".webp":
            raise ValueError("Prepared training images must be lossless WebP")
        results[token] = {
            "path": file, "display_size": origin, "stored_size": stored,
            "sha256": media_key(row["webp_sha256"]), "reference_jpeg_sha256": media_key(row["reference_jpeg_sha256"]),
        }
    if seal["sample_count"] != len(results):
        raise ValueError("Prepared training media index is incomplete")
    return results


def approved_archive(args, plans, stage, registry, class_ids, photo_overlaps, *,
                     video_prefix=None, video_segments=None, video_timing_index=None, staged_video=None,
                     prepared_training=None, excluded=None):
    video_prefix = video_prefix or {}
    video_segments = video_segments or {}
    video_timing_index = video_timing_index or {}
    staged_video = staged_video or {}
    seen = set()
    for review in plans:
        key, relative, bundle_path, source, bundle, annotations, provenance = version(args.archive, review)
        split, kind = review["split"], review["type"]
        if split not in SPLITS or key in seen:
            raise ValueError(f"Repeated archive resource or invalid split: {key}")
        seen.add(key)
        group = evidence(review["group_id"])
        exposure = evidence(review["exposure_evidence"]) if split != "train" else None
        filename_clearance = None
        if kind == "PHOTO":
            overlap = photo_overlaps[key]
            if overlap["media_sha256"] != review["media_sha256"]:
                raise ValueError(f"Photo differs from the cross-library overlap inventory: {key}")
            if split != "train" and "train" in overlap["exact_legacy_splits"]:
                raise ValueError(f"Held-out photo overlaps with historical training: {key}")
            if split != "train" and "train" in overlap["same_name_legacy_splits"]:
                filename_clearance = evidence(review.get("filename_match_clearance"))
        frames = review["frames"]
        frame_ids = [row["frame_id"] for row in frames]
        if not frames or len(frame_ids) != len(set(frame_ids)):
            raise ValueError(f"Empty or repeated frame approval: {key}")
        prepared = None
        if prepared_training is not None and split == "train":
            prepared = {n: prepared_training[key, review["bundle_sha256"], review["media_sha256"], n]
                        for n in frame_ids}
        staged_refs = staged_video.get(review["media_sha256"], {})
        use_staged = kind == "VIDEO" and all((key, review["bundle_sha256"], n) in staged_refs for n in frame_ids)
        before = None
        if prepared is None and not use_staged:
            before = source.stat()
            check_file(source, review["media_sha256"])
        if kind == "PHOTO" and (frame_ids != [None] or frames[0]["ts_ms"] is not None):
            raise ValueError(f"Photo approval must describe a single still: {key}")
        photo_geometry = None
        if kind == "PHOTO" and prepared is None:
            with Image.open(source) as original:
                photo_geometry = (*original.size, original.getexif().get(274, 1))
        rows = []
        for frame in frames:
            try:
                rows.append(reviewed_boxes(frame, annotations, class_ids, registry, photo_geometry,
                                           training=split == "train"))
            except BoxGeometryError as error:
                if split != "train" or excluded is None:
                    raise
                emit(excluded, {
                    "origin": f"archive_{kind.lower()}", "resource_key": key,
                    "frame_id": frame["frame_id"], "reason": error.reason, "detail": str(error),
                })
        if not rows:
            continue
        frames = [frame for _, frame in rows]
        saved = stage / "metadata/source-bundles" / relative.relative_to("raw/annotations")
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle_path, saved)
        if digest(json.loads(saved.read_bytes())) != review["bundle_sha256"]:
            raise ValueError(f"Annotation snapshot changed while copying: {key}")
        with tempfile.TemporaryDirectory(dir=stage) as directory:
            work = Path(directory)
            video_timing = {}
            frame_provenance = {}
            if prepared is not None:
                images, times = {}, {}
                for frame in frames:
                    n = frame["frame_id"]
                    item = prepared[n]
                    if tuple(frame["display_size"]) != item["display_size"]:
                        raise ValueError(f"Prepared training media conflicts with reviewed display size: {key}")
                    images[n] = item["path"]
                    times[n] = None
                    frame_provenance[n] = {"prepared_training_media": {k: item[k] for k in
                                            ("stored_size", "sha256", "reference_jpeg_sha256")}}
            elif kind == "VIDEO":
                time_basis = review.get("video_time_basis", "first_decoded_frame")
                if "video_time_basis_evidence" in review:
                    video_timing["video_time_basis_evidence"] = review["video_time_basis_evidence"]
                video_timing["video_time_basis"] = time_basis
                sha = review["media_sha256"]
                prefix, segments = video_prefix.get(sha, {}), video_segments.get(sha, {})
                if prefix.keys() & segments.keys():
                    raise ValueError(f"Same frame appears in both video recovery inputs: {sha}")
                if use_staged:
                    images, times, frame_provenance = copy_verified_video_frames(
                        staged_refs, frames, work, key, review["bundle_sha256"], time_basis,
                    )
                elif prefix or segments:
                    images, times, frame_provenance = copy_verified_video_frames(
                        {**prefix, **segments}, frames, work, key, review["bundle_sha256"], time_basis,
                    )
                else:
                    verified_offsets = None
                    timing = video_timing_index.get((review["resource_id"], sha, review["bundle_sha256"], time_basis))
                    if timing is not None:
                        video_timing["video_timing_receipt_sha256"], offsets = timing
                        verified_offsets = {frame["frame_id"]: offsets[frame["frame_id"]] for frame in frames}
                    images, times = video_frames(source, frames, work, time_basis=time_basis,
                                                 verified_offsets=verified_offsets)
            else:
                path = work / "photo.jpg"
                training_photo(source, path, frames[0]["display_size"])
                images, times = {None: path}, {None: None}
            for labels, frame in rows:
                n = frame["frame_id"]
                size = prepared[n]["stored_size"] if prepared is not None else tuple(frame["display_size"])
                sample = key if n is None else f"{key}__f{n}"
                with Image.open(images[n]) as image:
                    if image.size != size or (prepared is not None and image.format != "WEBP"):
                        raise ValueError(f"Decoded frame size disagrees with approval: {sample}")
                yield sample, split, f"archive_{kind.lower()}", images[n], labels, {
                    "resource_key": key, "resource_id": review["resource_id"], "source_media": bundle["file"]["path"],
                    "original_sha256": review["media_sha256"], "group_id": group, "exposure_evidence": exposure,
                    "filename_match_clearance": filename_clearance,
                    "annotation_bundle": str(saved.relative_to(stage)), "annotation_hashes": provenance,
                    "archive_bundle_path": str(relative), "reviewed_frame": frame, "decoded_timestamp_ms": times[n],
                    **video_timing, **frame_provenance.get(n, {}),
                }
        if before is not None:
            after = source.stat()
            if (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
                raise ValueError(f"Archive media changed during export: {source.name}")


def legacy_samples(args, rows, reviewed_regression, excluded, legacy_holdout=None):
    held = {} if legacy_holdout is None else legacy_holdout
    for row in rows:
        decision, sha = row["decision"], row["sha256"]
        if decision not in ("training_candidate", "regression_candidate"):
            emit(excluded, {"origin": "legacy", "source_media": row["image"], "reason": decision})
            continue
        if decision == "regression_candidate" and sha not in reviewed_regression:
            emit(excluded, {"origin": "legacy", "source_media": row["image"], "reason": "regression_review_pending"})
            continue
        split, exposure = ("train", None) if decision == "training_candidate" else reviewed_regression.pop(sha)
        group_id = json.dumps(row["camera_day_from_filename"]) if row["camera_day_from_filename"] else sha
        selected = held.pop(sha, None)
        if getattr(args, "small_class_train_test", False):
            split, exposure = "train", None
        if selected is not None:
            if decision != "training_candidate" or group_id != selected["legacy_group_id"]:
                raise ValueError("The historical holdout sample no longer matches its approved group")
            split, exposure = "test", evidence(selected["exposure_evidence"])
        original = Path(row["image"])
        source = (
            cached_image(args.legacy_media_cache, sha) if args.legacy_media_cache is not None
            else local_child(args.legacy_root, Path(row["historical_split"]) / "images" / original.name)
        )
        if (split == "train" or selected is not None) and row["rows"]:
            if row.get("dimensions") and "orientation" in row:
                w, h = row["dimensions"]
                orientation = row["orientation"]
            else:
                with Image.open(source) as image:
                    w, h = image.size
                    orientation = image.getexif().get(274, 1)
            if orientation in (5, 6, 7, 8):
                w, h = h, w
            try:
                for _, x, y, width, height in row["rows"]:
                    if not (
                        -LEGACY_EDGE_TOLERANCE <= x-width/2 <= x+width/2 <= 1+LEGACY_EDGE_TOLERANCE
                        and -LEGACY_EDGE_TOLERANCE <= y-height/2 <= y+height/2 <= 1+LEGACY_EDGE_TOLERANCE
                    ):
                        raise BoxGeometryError("Historical training box is outside its reference image")
                    check_training_box(width*w, height*h, (w, h))
            except BoxGeometryError as error:
                if selected is not None:
                    raise ValueError(f"Historical holdout image has a box outside the accepted policy: {sha}") from error
                emit(excluded, {"origin": "legacy", "source_media": str(original), "reason": error.reason,
                               "detail": str(error)})
                continue
        yield f"legacy_{sha}", split, "legacy", source, row["rows"], {
            "original_sha256": sha, "source_media": str(original),
            "group_id": group_id,
            "source_label_sha256": row.get("source_label_sha256"), "background_source": row.get("background_source"),
            "exposure_evidence": exposure,
        }
    if reviewed_regression:
        raise ValueError(f"{len(reviewed_regression)} reviewed legacy test samples are missing from the candidates")
    if held:
        raise ValueError(f"{len(held)} historical holdout samples are missing from the candidates")


def register(groups, key, split):
    previous = groups.setdefault(key, split)
    if previous != split:
        raise ValueError(f"Source content or capture group crosses held-out splits: {key}")


def photo_identity_groups(receipt_path, manifest):
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["status"] != "display_identity_groups_and_raw_labels_audited":
        raise ValueError("Photo identity input needs a completed displayed-pixel audit")
    check_file(manifest, receipt["files"][manifest.name])
    expected_media, display_by_media = {}, {}
    for row in records(manifest, compressed=True):
        if row["same_split_required"] is not True or not row["members"]:
            raise ValueError("Reviewed identical photos must share one split")
        display = media_key(row["displayed_rgb_sha256"])
        for member in row["members"]:
            key = media_key(member["resource_key"])
            if member["type"] != "PHOTO" or key != resource_key("PHOTO", member["resource_id"]):
                raise ValueError("Invalid photo identity member")
            sha = media_key(member["media_sha256"])
            if expected_media.setdefault(key, sha) != sha or display_by_media.setdefault(sha, display) != display:
                raise ValueError("Photo identity evidence disagrees about the original or displayed digest")
    group_sizes = Counter(display_by_media.values())
    # Original digests already cover groups with only one file hash.
    displays = {sha: display for sha, display in display_by_media.items() if group_sizes[display] > 1}
    return expected_media, displays


def capture_link_groups(path, *, photo_members=None, display_groups=None):
    expected_media = dict(photo_members or {})
    neighbors = defaultdict(set)
    links = () if path is None else records(path, compressed=path.suffix == ".gz")
    for row in links:
        if row.get("review") != "same_capture_event":
            continue
        evidence(row.get("review_evidence"))
        pair = []
        for kind in ("photo", "video"):
            key = media_key(row[f"{kind}_key"])
            sha = media_key(row[f"{kind}_sha256"])
            if expected_media.setdefault(key, sha) != sha:
                raise ValueError(f"Capture links disagree about the media SHA256: {key}")
            pair.append(sha)
        photo, video = pair
        neighbors[photo].add(video)
        neighbors[video].add(photo)

    representatives = {}
    for sha, display in (display_groups or {}).items():
        first = representatives.setdefault(display, sha)
        if first != sha:
            neighbors[first].add(sha)
            neighbors[sha].add(first)

    groups = {}
    for sha in neighbors:
        if sha in groups:
            continue
        component, pending = {sha}, [sha]
        while pending:
            new = neighbors[pending.pop()] - component
            component.update(new)
            pending.extend(new)
        groups.update(dict.fromkeys(component, digest(sorted(component))))
    return expected_media, groups


def validate_capture_splits(archive_reviews, expected_media, capture_groups, *, declared_splits=None):
    splits = {}
    declared = set() if declared_splits is None else declared_splits
    for review in archive_reviews:
        split = review["split"]
        if split not in SPLITS:
            raise ValueError("Invalid reviewed archive split")
        declared.add(split)
        key = resource_key(review["type"], review["resource_id"])
        sha = review["media_sha256"]
        if key in expected_media and expected_media[key] != sha:
            raise ValueError(f"Media SHA256 differs from its reviewed capture link: {key}")
        if sha in capture_groups:
            register(splits, ("capture_link", capture_groups[sha]), split)
    return splits


def add_samples(samples, stage, manifest, excluded, counters, groups, images_seen, lists, class_count,
                link_legacy=False, capture_groups=None, compact_train_video=False, display_groups=None,
                verified_legacy=None):
    capture_groups = capture_groups or {}
    display_groups = display_groups or {}
    for key, split, origin, path, labels, metadata in samples:
        original = metadata["original_sha256"]
        register(groups, ("original", original), split)
        register(groups, ("event", metadata["group_id"]), split)
        if original in capture_groups:
            capture = capture_groups[original]
            register(groups, ("capture_link", capture), split)
            metadata = {**metadata, "capture_link_group": capture}
        display_identity = None
        if origin in ("legacy", "archive_photo") and original in display_groups:
            display = display_groups[original]
            display_identity = ("displayed_photo", display)
            register(groups, display_identity, split)
            metadata = {**metadata, "displayed_rgb_sha256": display}
        normalized = set()
        for code, x, y, w, h in labels:
            if (
                type(code) is not int or not 0 <= code < class_count
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h))
                or not (w > 0 and h > 0)
            ):
                raise ValueError(f"Invalid normalized YOLO label on {key}")
            normalized.add((code, x, y, w, h))
        label_text = "".join(f"{code} {x:.10g} {y:.10g} {w:.10g} {h:.10g}\n"
                             for code, x, y, w, h in sorted(normalized))
        signature = digest(label_text)
        frame = metadata.get("reviewed_frame", {}).get("frame_id")
        source_identity = ("source", original, frame)
        if source_identity in images_seen:
            if images_seen[source_identity] != signature:
                raise ValueError(f"Identical source image or video frame has conflicting labels: {key}")
            counters["duplicate"][origin] += 1
            emit(excluded, {"origin": origin, "key": key, "reason": "duplicate_source"})
            continue
        prepared = metadata.get("prepared_training_media")
        stored_size = None
        if prepared:
            stored_size = prepared["stored_size"]
        elif compact_train_video and split == "train" and origin == "archive_video":
            display_size = tuple(metadata["reviewed_frame"]["display_size"])
            resized = training_frame_size(display_size)
            if min(resized) >= 10:
                stored_size = resized
        suffix = ".webp" if stored_size is not None else ".jpg"
        image_path = stage / "images" / split / (key + suffix)
        target = stage / "labels" / split / (key + ".txt")
        link = link_legacy and origin == "legacy"
        prepared_link = False
        reference_sha = None
        if prepared:
            check_file(path, prepared["sha256"])
            info = path.stat()
            prepared_link = info.st_dev == stage.stat().st_dev and (info.st_mode & 0o777) == 0o400
            if prepared_link:
                os.link(path, image_path, follow_symlinks=False)
            else:
                shutil.copyfile(path, image_path)
            reference_sha = prepared["reference_jpeg_sha256"]
            metadata = {**metadata, "reference_jpeg_sha256": reference_sha, "stored_image_size": stored_size}
        elif stored_size is not None:
            reference_sha = checksum(path)
            write_lossless_training_frame(path, image_path, display_size, stored_size)
            metadata = {**metadata, "reference_jpeg_sha256": reference_sha, "stored_image_size": stored_size}
        elif link:
            image_sha, image_fingerprint = link_cached_image_with_fingerprint(path, image_path, original, verified_legacy)
            metadata = {**metadata, "legacy_image_fingerprint": image_fingerprint}
        else:
            shutil.copyfile(path, image_path)
        if not link:
            image_sha = checksum(image_path)
        if prepared and image_sha != prepared["sha256"]:
            raise ValueError(f"Prepared training image changed during export: {path}")
        if origin == "legacy" and image_sha != metadata["original_sha256"]:
            raise ValueError(f"Historical photo no longer matches its scan: {path}")
        # Resizing can make distinct source frames identical at 640. Keep the original sample identity.
        image_identity = ("image", reference_sha or image_sha)
        register(groups, image_identity, split)
        duplicate_image = image_identity in images_seen
        duplicate_display = display_identity is not None and display_identity in images_seen
        if duplicate_image and images_seen[image_identity] != signature:
            raise ValueError(f"Identical image has conflicting labels: {key}")
        if duplicate_display and images_seen[display_identity] != signature:
            raise ValueError(f"Identical displayed photo has conflicting labels: {key}")
        if display_identity is not None:
            images_seen[display_identity] = signature
        images_seen[image_identity] = images_seen[source_identity] = signature
        if duplicate_image or duplicate_display:
            image_path.unlink()
            counters["duplicate"][origin] += 1
            reason = "duplicate_image" if duplicate_image else "duplicate_displayed_photo"
            emit(excluded, {"origin": origin, "key": key, "reason": reason})
            continue
        target.write_text(label_text, encoding="ascii")
        if not (link or prepared_link):
            image_path.chmod(0o400)
        target.chmod(0o400)
        relative = "./" + str(image_path.relative_to(stage))
        lists[split].append(relative)
        if split == "test":
            cohort = "legacy" if origin == "legacy" else "archive"
            lists[f"test-{cohort}"].append(relative)
        counters[split][origin] += 1
        if prepared:
            counters["prepared_archive_training"][origin] += 1
        elif stored_size is not None:
            counters["compact_training_video"]["frames"] += 1
        class_ids = sorted({row[0] for row in normalized})
        counters[f"{split}_class_boxes"].update(row[0] for row in normalized)
        counters[f"{split}_class_images"].update(class_ids)
        emit(manifest, {
            **metadata, "key": key, "split": split, "origin": origin, "image": relative,
            "image_sha256": image_sha, "label": str(target.relative_to(stage)),
            "label_sha256": checksum(target), "class_ids": class_ids,
        })


def freeze(args, stage):
    small_class = getattr(args, "small_class_train_test", False)
    splits = ("train", "test") if small_class else SPLITS
    holdout_path = getattr(args, "legacy_holdout", None)
    holdout_evidence = {}
    if holdout_path is not None:
        if not small_class:
            raise ValueError("Historical holdout assignments require the two-split policy")
        holdout_evidence = {"legacy_holdout_assignments": holdout_path,
                            "mixed_archive_collection_receipt": args.accepted.parent / "receipt.json"}
    legacy_receipt = args.legacy_partitions / "receipt.json"
    inputs = {
        "archive_reviews": args.accepted, "legacy_partitions": legacy_receipt,
        "legacy_regression_reviews": args.legacy_test, "class_registry": args.classes,
    }
    verified_root = getattr(args, "verified_legacy_cache", None)
    legacy_evidence = {}
    if verified_root is not None:
        legacy_evidence = {
            "verified_legacy_receipt": verified_root / "receipt.json",
            "verified_legacy_media": verified_root / "verified-legacy-media.jsonl.gz",
        }
        inputs.update(legacy_evidence)
    capture_links = getattr(args, "capture_links", None)
    if capture_links is not None:
        inputs["capture_links"] = capture_links
    photo_identity = getattr(args, "photo_identity", None)
    photo_members, display_groups = {}, {}
    if photo_identity is not None:
        identity_receipt = photo_identity / "receipt.json"
        identity_manifest = photo_identity / "photo-display-identity-groups.jsonl.gz"
        inputs["photo_identity_receipt"] = identity_receipt
        inputs["photo_identity_groups"] = identity_manifest
    prefix_root = getattr(args, "verified_video_prefix", None)
    prefix_inputs = verified_prefix_inputs(prefix_root) if prefix_root is not None else {}
    segment_root = getattr(args, "verified_video_segments", None)
    segment_inputs = verified_segment_inputs(segment_root) if segment_root is not None else {}
    staged_root = getattr(args, "staged_video_frames", None)
    staged_inputs = staged_video_inputs(staged_root) if staged_root is not None else {}
    prepared_root = getattr(args, "prepared_archive_training", None)
    prepared_evidence = ({
        "prepared_training_receipt": prepared_root / "receipt.json",
        "prepared_training_index": prepared_root / "training-media.jsonl.gz",
    } if prepared_root is not None else {})
    media_evidence_inputs = {**prefix_inputs, **segment_inputs, **staged_inputs, **prepared_evidence}
    inputs.update(media_evidence_inputs)
    inputs.update(holdout_evidence)
    input_hashes = {key: checksum(path) for key, path in inputs.items()}
    legacy_holdout = None
    mixed_count = 0
    if holdout_evidence:
        collection = json.loads(holdout_evidence["mixed_archive_collection_receipt"].read_bytes())
        if (collection["split_policy"] != "mixed_legacy_archive_train_test"
                or collection["files"][args.accepted.name] != input_hashes["archive_reviews"]
                or collection["legacy_holdout_sha256"] != input_hashes["legacy_holdout_assignments"]):
            raise ValueError("Historical holdout assignment and archive approval set do not match")
        mixed_count = collection["legacy_test_images"]
        legacy_holdout = {}
        for row in records(holdout_path, compressed=holdout_path.suffix == ".gz"):
            sha = media_key(row["sha256"])
            evidence(row["legacy_group_id"])
            if sha in legacy_holdout:
                raise ValueError("Historical holdout lists the same image twice")
            legacy_holdout[sha] = row
        if not mixed_count or mixed_count != len(legacy_holdout):
            raise ValueError("Historical holdout count differs from its collection receipt")
    verified_legacy = None
    if legacy_evidence:
        verified_legacy = load_verified_cache(
            args.legacy_media_cache, legacy_evidence["verified_legacy_receipt"], legacy_evidence["verified_legacy_media"],
            input_hashes["legacy_partitions"], input_hashes["verified_legacy_media"],
        )
    if photo_identity is not None:
        photo_members, display_groups = photo_identity_groups(identity_receipt, identity_manifest)
    archive_compressed = args.accepted.suffix == ".gz"
    expected_media, capture_groups = capture_link_groups(
        capture_links, photo_members=photo_members, display_groups=display_groups,
    )
    archive_splits = set()
    groups = validate_capture_splits(records(args.accepted, compressed=archive_compressed),
                                     expected_media, capture_groups, declared_splits=archive_splits)
    registry, class_ids, _ = load_registry(args.classes)
    old = json.loads(legacy_receipt.read_bytes())
    if old["status"] != "candidate_partitions":
        raise ValueError("Legacy partitions have not completed")
    old_approvals = {}
    for row in records(args.legacy_test, compressed=args.legacy_test.suffix == ".gz"):
        sha = row["sha256"]
        split = row.get("split", "test")
        if sha in old_approvals or split not in ("val", "test"):
            raise ValueError("Repeated legacy regression approval or invalid held-out split")
        old_approvals[sha] = (split, evidence(row["exposure_evidence"]))
    if not old_approvals:
        raise ValueError("The historic regression set needs at least one accepted sample")
    if not archive_splits:
        raise ValueError("No approved archive data")
    legacy_splits = {split for split, _ in old_approvals.values()}
    if small_class and "val" in archive_splits:
        raise ValueError("The train/test policy needs every approved sample assigned to train or test")
    missing = []
    if not small_class and "test" not in legacy_splits:
        missing.append("historical regression test")
    if "train" not in archive_splits:
        missing.append("archive training")
    if "test" not in archive_splits:
        missing.append("independent archive test")
    if not small_class and "val" not in legacy_splits | archive_splits:
        missing.append("validation")
    if missing:
        raise ValueError("Missing reviewed split declarations: " + ", ".join(missing))

    video_prefix = verified_prefix_index(prefix_inputs) if prefix_inputs else {}
    video_segments = verified_segment_index(segment_inputs) if segment_inputs else {}
    staged_video = staged_video_index(staged_inputs, input_hashes["archive_reviews"]) if staged_inputs else {}
    prepared_training = (prepared_training_index(
        prepared_evidence["prepared_training_receipt"], prepared_evidence["prepared_training_index"],
        input_hashes["archive_reviews"],
    ) if prepared_evidence else None)
    video_timing_index = {}
    timing_roots = getattr(args, "verified_video_timing", None)
    if timing_roots:
        timing_files, video_timing_index = verified_video_timing(
            timing_roots, records(args.accepted, compressed=archive_compressed),
        )
        for name, (path, sha) in timing_files.items():
            media_evidence_inputs[name] = inputs[name] = path
            input_hashes[name] = sha
    old_rows = check_file(args.legacy_partitions / "legacy-partitions.jsonl.gz", old["files"]["legacy-partitions.jsonl.gz"])
    overlaps = check_file(args.legacy_partitions / "archive-photo-overlap.jsonl.gz", old["files"]["archive-photo-overlap.jsonl.gz"])
    plans = records(args.accepted, compressed=archive_compressed)

    photo_overlaps = {row["resource_key"]: row for row in records(overlaps)}
    if groups:
        for row in photo_overlaps.values():
            group = capture_groups.get(row["media_sha256"])
            if "train" in row["exact_legacy_splits"] and groups.get(("capture_link", group)) in ("val", "test"):
                raise ValueError(f"Reviewed capture group overlaps with historical training: {group}")
    for split in splits:
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)
    counters, images_seen, lists = defaultdict(Counter), {}, defaultdict(list)
    with (
        gzip.open(stage / "manifest.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as manifest,
        gzip.open(stage / "excluded.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as excluded,
    ):
        old_samples = legacy_samples(args, records(old_rows), old_approvals, excluded, legacy_holdout)
        new_samples = approved_archive(
            args, plans, stage, registry, class_ids, photo_overlaps, video_prefix=video_prefix,
            video_segments=video_segments, video_timing_index=video_timing_index, staged_video=staged_video,
            prepared_training=prepared_training, excluded=excluded,
        )
        for samples in (old_samples, new_samples):
            add_samples(samples, stage, manifest, excluded, counters, groups, images_seen, lists, len(registry),
                        link_legacy=args.legacy_media_cache is not None, capture_groups=capture_groups,
                        compact_train_video=getattr(args, "compact_train_video", False), display_groups=display_groups,
                        verified_legacy=verified_legacy)
    if not counters["train"]["legacy"] or (not small_class and not lists["test-legacy"]):
        raise ValueError("The approved historic data needs training and regression samples")
    if holdout_evidence and counters["test"]["legacy"] != mixed_count:
        raise ValueError("Frozen historical holdout count differs from its approved partition")
    if not (counters["train"]["archive_photo"] + counters["train"]["archive_video"]) or not lists["test-archive"]:
        raise ValueError("The approved archive needs distinct training and independent test samples")
    if not small_class and not lists["val"]:
        raise ValueError("The approved dataset needs a validation split")
    if small_class:
        train_classes, test_classes = counters["train_class_images"], counters["test_class_images"]
        if any(train_classes[code] == 0 or train_classes[code] + count <= 3 for code, count in test_classes.items()):
            raise ValueError("A test class has three or fewer distinct images or no remaining training image")

    for split, paths in lists.items():
        (stage / f"{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    shutil.copyfile(args.classes, stage / "classes.json")
    for key, path in inputs.items():
        check_file(path, input_hashes[key])
    check_file(stage / "classes.json", input_hashes["class_registry"])
    write_json(stage / "class-counts.json", {
        split: {"images": counters[f"{split}_class_images"], "boxes": counters[f"{split}_class_boxes"]}
        for split in splits
    })
    sample_lists = {split: f"{split}.txt" for split in splits}
    write_json(stage / "data.yaml", {
        **sample_lists, "val": "test.txt" if small_class else "val.txt", "names": [row["name"] for row in registry],
    })
    artifacts = (
        "data.yaml", "classes.json", "manifest.jsonl.gz", "excluded.jsonl.gz", "class-counts.json",
        *sample_lists.values(), "test-archive.txt",
    )
    if not small_class or holdout_evidence:
        artifacts += ("test-legacy.txt",)
    if capture_links is not None:
        name = "metadata/reviewed-capture-links.jsonl" + (".gz" if capture_links.suffix == ".gz" else "")
        shutil.copyfile(capture_links, stage / name)
        check_file(stage / name, input_hashes["capture_links"])
        artifacts += (name,)
    if photo_identity is not None:
        for key, name in (
            ("photo_identity_receipt", "metadata/photo-display-identity-receipt.json"),
            ("photo_identity_groups", "metadata/photo-display-identity-groups.jsonl.gz"),
        ):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inputs[key], stage / name)
            check_file(stage / name, input_hashes[key])
            artifacts += (name,)
    for key, path in {**media_evidence_inputs, **legacy_evidence, **holdout_evidence}.items():
        name = f"metadata/{key}{''.join(path.suffixes)}"
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, stage / name)
        check_file(stage / name, input_hashes[key])
        artifacts += (name,)
    receipt = {
        "purpose": "comparison", "status": "frozen",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "inputs": input_hashes,
        "split_sizes": {split: len(lists[split]) for split in splits},
        "train_box_policy": {
            "input_size": TRAIN_IMAGE_SIZE, "min_short_side_px": MIN_TRAIN_BOX_SIDE,
            "max_aspect_ratio": MAX_TRAIN_BOX_ASPECT, "legacy_normalized_edge_tolerance": LEGACY_EDGE_TOLERANCE,
            "reject": "whole_sample",
        },
        "train_sources": {name: counters["train"][name] for name in ("legacy", "archive_photo", "archive_video")},
        "split_sources": {split: counters[split] for split in splits},
        "duplicates_skipped": counters["duplicate"],
        "files": {name: checksum(stage / name) for name in artifacts},
    }
    if small_class:
        receipt["split_policy"] = "small_class_train_test"
        receipt["test_fraction_target"] = 0.10
        receipt["training_only_class_max_images"] = 3
    if holdout_evidence:
        receipt["test_sources"] = {"legacy": mixed_count, "archive": len(lists["test-archive"])}
        receipt["legacy_test_historical_training_exposure"] = True
    if counters["compact_training_video"]["frames"]:
        receipt["compact_training_video"] = {
            "frames": counters["compact_training_video"]["frames"],
            "settings": compact_training_video_settings(),
        }
    if counters["prepared_archive_training"]:
        receipt["prepared_archive_training"] = {
            "sources": dict(counters["prepared_archive_training"]),
            "settings": compact_training_video_settings(),
        }
    write_json(stage / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "accepted", "legacy-partitions", "legacy-test", "classes", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--capture-links", type=Path, help="Reviewed same-capture photo and video links")
    parser.add_argument("--photo-identity", type=Path, help="Completed reviewed displayed-photo identity audit directory")
    parser.add_argument("--verified-video-prefix", type=Path, help="Completed verified prefix JPEG export directory")
    parser.add_argument("--verified-video-segments", type=Path, help="Verified IDR replay JPEG export directory")
    parser.add_argument("--verified-video-timing", type=Path, action="append",
                        help="Existing decoded video timing audit directory (may be repeated)")
    parser.add_argument("--staged-video-frames", type=Path, help="Frames verified and staged beside the source archive")
    parser.add_argument("--prepared-archive-training", type=Path,
                        help="Verified loader-size WebP media prepared from approved archive training sources")
    parser.add_argument("--compact-train-video", action="store_true",
                        help="Store training video frames as lossless WebP at the fixed 640 loader size")
    parser.add_argument("--small-class-train-test", action="store_true",
                        help="Freeze an approved train/test split with the test manifest shared by YOLO val")
    parser.add_argument("--legacy-holdout", type=Path, help="Verified retrospective historical test assignment")
    legacy = parser.add_mutually_exclusive_group(required=True)
    legacy.add_argument("--legacy-root", type=Path)
    legacy.add_argument("--legacy-media-cache", type=Path)
    parser.add_argument("--verified-legacy-cache", type=Path,
                        help="Completed checksum audit for the same managed legacy media cache and partitions")
    args = parser.parse_args()
    args.archive, out = args.archive.resolve(), args.out.resolve()
    source = (args.legacy_root or args.legacy_media_cache).resolve()
    if args.legacy_media_cache is not None:
        args.legacy_media_cache = check_cache(source)
    else:
        args.legacy_root = source
        if args.verified_legacy_cache is not None:
            parser.error("--verified-legacy-cache requires --legacy-media-cache")
    if out == source or source in out.parents:
        parser.error("Output must be outside the historical dataset or media cache")
    if (out == args.archive or args.archive in out.parents) and args.archive / "exports/yolo" not in out.parents:
        parser.error("Training versions within the archive must be under exports/yolo")
    os.umask(0o077)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.legacy_media_cache is not None and source.stat().st_dev != out.parent.stat().st_dev:
        parser.error("The media cache and frozen dataset must be on the same filesystem")
    with (out.parent / ("." + out.name + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            raise ValueError(f"Output version already exists: {out}")
        with tempfile.TemporaryDirectory(prefix="." + out.name + "-", dir=out.parent) as temporary:
            stage = Path(temporary)
            freeze(args, stage)
            stage.rename(out)
    print(f"{checksum(out / 'receipt.json')}  {out / 'receipt.json'}")


if __name__ == "__main__":
    main()
