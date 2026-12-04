#!/usr/bin/env python3
"""Screen training-only proposals with two existing models and stage independent views."""

import argparse
import base64
from collections import Counter
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from pbiomon_legacy_partitions import emit
from pbiomon_train import TRAIN_IMAGE_SIZE, check_file, checksum, write_json

PRIMARY_IOU = 0.75
SECONDARY_IOU = 0.30
SECONDARY_CONFIDENCE = 0.35
SECONDARY_SUPPORT_IOU = 0.50
MIN_TARGET_CONTRAST = 30.0
MIN_EDGE_MARGIN = 2.0
STRONG_PRIMARY_CONFIDENCE = 0.70
QUALITY_RULE = "whole_target_double_detector_review_v2"
COCO_ANIMALS_AND_PERSON = [0, *range(14, 24)]


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def overlaps(left, right):
    left, right = np.asarray(left, dtype=float).reshape(-1, 4), np.asarray(right, dtype=float).reshape(-1, 4)
    intersection = (np.minimum(left[:, None, 2:], right[None, :, 2:])
                    - np.maximum(left[:, None, :2], right[None, :, :2])).clip(0).prod(axis=-1)
    left_area = (left[:, 2:] - left[:, :2]).prod(axis=-1)
    right_area = (right[:, 2:] - right[:, :2]).prod(axis=-1)
    return intersection / (left_area[:, None] + right_area[None, :] - intersection)


def matched(candidate, detected, confidence, view_size):
    boxes = candidate["boxes"]
    if len(boxes) > len(detected):
        return "possible_unmatched_source_box", None
    w, h = candidate["display_size"]
    sx, sy = view_size[0] / w, view_size[1] / h
    scale = np.array([sx, sy, sx, sy])
    options = [np.asarray([p["xyxy"] for p in box["projections"]]) * scale for box in boxes]
    all_ious = [overlaps(points, detected) for points in options]
    matrix = np.asarray([ious.max(axis=0) for ious in all_ious])
    row_ids, matches = linear_sum_assignment(-matrix)
    if any(matrix[obj, detection] < PRIMARY_IOU for obj, detection in zip(row_ids, matches)):
        return "source_geometry_without_strong_match", None
    if any(confidence[j] >= 0.5 for j in set(range(len(detected))) - set(matches)):
        return "possible_unboxed_primary_detection", None
    selected, view_boxes = [], []
    for obj, detection in zip(row_ids, matches):
        match = all_ious[obj][:, detection]
        pos = int(match.argmax())
        proposal = boxes[obj]["projections"][pos]
        possible = options[obj][match >= PRIMARY_IOU]
        if (overlaps(options[obj][pos], possible) < 0.90).any() or (matrix[obj] >= PRIMARY_IOU).sum() > 1:
            return "ambiguous_geometry_or_individual_match", None
        if proposal.get("training_geometry_issue"):
            return proposal["training_geometry_issue"], None
        selected.append({**{k: v for k, v in boxes[obj].items() if k != "projections"},
                         "xyxy": proposal["xyxy"], "coordinate_bases": proposal["bases"],
                         "primary_iou": round(float(match[pos]), 6),
                         "primary_confidence": round(float(confidence[detection]), 6)})
        view_boxes.append(options[obj][pos])
    return "primary_geometry_supported", (selected, view_boxes)


def uncovered(boxes, prediction):
    detection = prediction.boxes.xyxy.cpu().numpy()
    confidence = prediction.boxes.conf.cpu().numpy()
    for i, ref in enumerate(overlaps(boxes, detection).max(axis=0)):
        if confidence[i] >= SECONDARY_CONFIDENCE and ref < SECONDARY_IOU:
            return True
    return False


def coverage_gate(image, selected, view_boxes, secondary_prediction):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    for points in view_boxes:
        x0, y0, x1, y1 = points
        if min(x0, y0, width - x1, height - y1) < MIN_EDGE_MARGIN:
            return "target_at_image_edge_requires_review"
        region = gray[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))]
        bottom, top = np.percentile(region, (10, 90))
        if top - bottom < MIN_TARGET_CONTRAST:
            return "low_target_contrast_requires_review"
    if uncovered(view_boxes, secondary_prediction):
        return "possible_unboxed_secondary_detection"
    secondary = secondary_prediction.boxes
    confirmed = False
    if len(secondary) >= len(view_boxes):
        iou = overlaps(view_boxes, secondary.xyxy.cpu().numpy())
        rows, cols = linear_sum_assignment(-iou)
        confirmed = all(iou[i, j] >= SECONDARY_SUPPORT_IOU for i, j in zip(rows, cols))
    if len(view_boxes) > 1 and not confirmed:
        return "multiple_target_geometry_needs_review"
    if not confirmed and min(box["primary_confidence"] for box in selected) < STRONG_PRIMARY_CONFIDENCE:
        return "weak_target_evidence_requires_review"
    return "detectors_support_review"


def view_pixels(item):
    raw = base64.b64decode(item["jpeg"], validate=True)
    if hashlib.sha256(raw).hexdigest() != item["view_sha256"]:
        raise ValueError("Media review view does not match its source stream checksum")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or list(image.shape[1::-1]) != item["view_size"]:
        raise ValueError("Media review view has a different decoded geometry")
    return image, raw


def keep_view(root, folder, item, jpeg):
    sha = item["view_sha256"]
    cache = root / folder / sha[:2] / f"{sha}.jpg"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.is_file():
        cache.write_bytes(jpeg)
    return str(cache.relative_to(root))


def main(args, data):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(args.out / "yolo-config")
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    primary = YOLO(str(check_file(args.primary, args.primary_sha256)), task="detect")
    secondary = YOLO(str(check_file(args.secondary, args.secondary_sha256)), task="detect")
    inference = {"imgsz": TRAIN_IMAGE_SIZE, "device": 0, "half": True, "verbose": False,
                 "agnostic_nms": True, "rect": False, "max_det": 100}

    def second(items):
        return secondary.predict(items, **inference, conf=SECONDARY_CONFIDENCE, classes=COCO_ANIMALS_AND_PERSON)

    known = cv2.imread(str(args.control))
    if known is None or not uncovered([[3.7671, 906.9887, 497.6731, 1372.7120]], second(known)[0]):
        raise ValueError("Independent coverage model did not detect the known missing second animal")

    counts = Counter()
    first = json.loads(next(data))
    if first.get("scope") != "full_archive_media_views" or first.get("type") != "header":
        raise ValueError("Media review input has no full-archive scope")

    def result(out, entry, decision, **metadata):
        emit(out, {**entry, "status": decision, **metadata})
        counts[f"{entry.get('split', 'source')}:{decision}"] += 1
        counts["accounted_refs"] += 1

    def independent(out, item, jpeg):
        path = keep_view(args.out, "test-views", item, jpeg)
        for entry in item["references"]:
            result(out, entry, "independent_review_needed", view_size=item["view_size"],
                   view_sha256=item["view_sha256"], photo_identity=item.get("displayed_rgb_sha256"),
                   gray16=item["gray16"], view_path=path)

    def review(out, batch):
        media = [view_pixels(item) for item in batch]
        images = [image for image, _ in media]
        defaults = {"conf": 0.256, **inference}
        predictions = primary.predict(images, **defaults)
        if len(predictions) != len(batch):
            raise ValueError("Primary detector did not return a result for every view")
        supported = []
        image_indices = set()
        for i, (view, prediction) in enumerate(zip(batch, predictions)):
            geometry = prediction.boxes.xyxy.cpu().numpy()
            confidence = prediction.boxes.conf.cpu().numpy()
            multi = any(len(entry["boxes"]) > 1 for entry in view["references"])
            witness_stride = 19 if multi else 197
            common = {"view_sha256": view["view_sha256"], "photo_identity": view.get("displayed_rgb_sha256"),
                      "gray16": view["gray16"], "view_size": view["view_size"]}
            if int(view["view_sha256"][:8], 16) % witness_stride == 0:
                common["view_path"] = keep_view(args.out, "training-review-views", view, media[i][1])
            for entry in view["references"]:
                decision, hit = matched(entry, geometry, confidence, view["view_size"])
                if hit:
                    supported.append((i, entry, common, *hit))
                    image_indices.add(i)
                else:
                    result(out, entry, decision, **common)
        if supported:
            positions = sorted(image_indices)
            confirms = second([images[i] for i in positions])
            if len(confirms) != len(positions):
                raise ValueError("Secondary detector did not return a result for every view")
            vetoes = dict(zip(positions, confirms))
            for i, entry, common, resolved, points in supported:
                state = coverage_gate(images[i], resolved, points, vetoes[i])
                result(out, entry, state, **common, selected_boxes=resolved)

    partial = args.out / "review-results.partial.jsonl.gz"
    final = args.out / "review-results.jsonl.gz"
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as out:
        batch = []
        for line in data:
            item = json.loads(line)
            if item["type"] == "complete":
                source_counts = item["counts"]
                break
            if item["type"] == "unavailable_view":
                result(out, item, item["reason"])
                continue
            if item["type"] != "view" or not item["references"]:
                raise ValueError("Unexpected media review record")
            roles = {entry["split"] for entry in item["references"]}
            if roles == {"train"}:
                batch.append(item)
            elif len(roles) == 1 and roles <= {"val", "test"}:
                _, jpeg = view_pixels(item)
                independent(out, item, jpeg)
            else:
                raise ValueError("Independent review input shared train and held-out content")
            if len(batch) >= args.batch:
                review(out, batch)
                batch = []
                write_json(args.out / "review-progress.json", {"at": now(), "counts": dict(counts)})
        else:
            raise EOFError("Media review stream stopped before the source receipt")
        if batch:
            review(out, batch)
    if counts["accounted_refs"] != first["candidate_refs"] or counts["accounted_refs"] != source_counts["accounted_refs"]:
        raise ValueError("The picture review did not account for every proposed reference")
    partial.rename(final)
    write_json(args.out / "receipt.json", {
        "status": "picture_review_screened", "at": now(), "input": first, "source_counts": source_counts,
        "model_sha256": [args.primary_sha256, args.secondary_sha256], "known_missing_target_probe": "detected",
        "quality_rule": QUALITY_RULE,
        "training_view_sample_stride": {"single_target": 197, "multiple_targets": 19},
        "counts": dict(counts), "files": {final.name: checksum(final)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "secondary", "control", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("primary", "secondary"):
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    with gzip.open(sys.stdin.buffer, "rt", encoding="utf-8") as data:
        main(args, data)
