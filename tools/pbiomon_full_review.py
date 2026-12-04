#!/usr/bin/env python3
"""Prepare a source-linked, whole-archive review of Pbiomon photos and marked frames."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

from pbiomon_classes import expert_aliases, load_registry
from pbiomon_freeze_dataset import (
    BoxGeometryError, box_pixels, check_training_box, reviewed_traits,
    verified_prefix_index, verified_prefix_inputs, verified_segment_index, verified_segment_inputs,
)
from pbiomon_legacy_partitions import emit, records
from pbiomon_sync import resource_key
from pbiomon_train import check_file, checksum, local_child, write_json


ARCHIVE_FAILURES = {
    "archive_revision_pending", "immutable_bundle_missing", "media_identity_missing",
    "missing_final_identification", "source_annotation_identity_mismatch",
}
RESULTS = {
    "decoded": "decoded_reference",
    "prefix": "verified_prefix",
    "segment": "verified_segment",
}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sealed_input(folder, name, expected_status):
    receipt = folder / "receipt.json"
    seal = json.loads(receipt.read_bytes())
    if seal["status"] != expected_status:
        raise ValueError(f"Input receipt is not complete: {receipt}")
    return seal, check_file(folder / name, seal["files"][name])


def frame_references(decoded, prefixes, segments):
    """Bind decoded display dimensions and recovery JPEGs to original media identity."""
    references = defaultdict(dict)
    for row in records(decoded):
        source = row["approval_header"]
        sha = source["media_sha256"]
        geometries = row["coded_stream_geometry"]
        rotations = {item["rotation"] or 0 for item in geometries}
        rotation = next(iter(rotations)) if len(rotations) == 1 else None
        if rotation not in (0, 90, -90, 180, -180, 270, -270):
            continue
        for n, _, _, _, width, height in row["frames"]:
            size = (height, width) if abs(rotation) in (90, 270) else (width, height)
            by_frame = references[sha]
            previous = by_frame.setdefault(n, (size, RESULTS["decoded"], None, None))
            if previous[0] != size:
                raise ValueError(f"Conflicting decoded display sizes: {sha} frame {n}")
    for kind, roots, inputs, load in (
        ("prefix", prefixes, verified_prefix_inputs, verified_prefix_index),
        ("segment", segments, verified_segment_inputs, verified_segment_index),
    ):
        for folder in roots:
            for sha, frames in load(inputs(folder)).items():
                for (_, _, n), row in frames.items():
                    recovered = (tuple(row["size"]), RESULTS[kind], str(row["jpeg"]), row["jpeg_sha256"])
                    previous = references[sha].setdefault(n, recovered)
                    if previous[0] != recovered[0] or (previous[3] and previous[3] != recovered[3]):
                        raise ValueError(f"Conflicting recovery frames: {sha} frame {n}")
    return references


def numeric_box(raw):
    return all(type(raw.get(k)) in (int, float) and math.isfinite(raw[k])
               for k in ("left", "top", "width", "height")) and (
        math.isfinite(raw["left"] + raw["width"]) and math.isfinite(raw["top"] + raw["height"])
    )


def old_scale(boxes):
    edges = [max(box["left"] + box["width"], box["top"] + box["height"])
             for box in boxes if numeric_box(box)]
    peak = max([1, *edges])
    if peak <= 10000:
        return 10000
    if peak <= 65536:
        return 65536
    return 2 ** math.ceil(math.log2(peak))


def photos_spaces(raw, geometry, scale, display_size):
    """Yield plausible projections. Their existence does not approve the source basis."""
    if raw.get("coordinateSpace") == "canvas":
        yield "canvas_600x440", raw, "canvas_600x440"
        return
    if raw.get("isAI") is not True and raw.get("coordinateSpace") != "source":
        yield "canvas_600x440", raw, "canvas_600x440"
    yield "raw_pixels", raw, "raw_pixels"
    if geometry[:2] != display_size or geometry[2] not in (0, 1):
        yield "display_pixels", raw, "display_pixels"
    w, h, _ = geometry
    if max(raw["left"] + raw["width"] - w, raw["top"] + raw["height"] - h) > 0:
        scaled = {**raw, "left": raw["left"] * w / scale, "top": raw["top"] * h / scale,
                  "width": raw["width"] * w / scale, "height": raw["height"] * h / scale}
        yield f"raw_scale_{scale}", scaled, "raw_pixels"


def projections(raw, kind, size, geometry, scale):
    if not numeric_box(raw) or raw["width"] <= 0 or raw["height"] <= 0:
        return []
    if kind == "VIDEO":
        if raw.get("coordinateSpace") == "canvas":
            return []
        spaces = (("decoded_display_pixels", raw, "display_pixels"),)
    else:
        spaces = photos_spaces(raw, geometry, scale, size)
    possible = {}
    for basis, coordinates, mode in spaces:
        try:
            xyxy = box_pixels(coordinates, mode, size, geometry)
        except ValueError:
            continue
        key = tuple(round(v, 6) for v in xyxy)
        if key in possible:
            possible[key]["bases"].append(basis)
            continue
        entry = {"xyxy": xyxy, "bases": [basis]}
        try:
            check_training_box(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1], size)
        except BoxGeometryError as error:
            entry["training_geometry_issue"] = error.reason
        possible[key] = entry
    return list(possible.values())


def annotated_boxes(row, names, aliases):
    items, unboxed = {}, []
    for source in row["source_annotations"]:
        species_id, raw_name = source["species_id"], source["species_name"]
        mapped = aliases.get(raw_name, ())
        reason = "ambiguous_species_alias" if raw_name not in names and len(mapped) > 1 else None
        species = next(iter(mapped)) if raw_name not in names and len(mapped) == 1 else raw_name
        if not source["boxes"]:
            unboxed.append(species_id)
        by_item = defaultdict(list)
        for raw in source["boxes"]:
            key = raw.get("attributeIndex")
            by_item[key if type(key) is int else None].append(raw)
        scales = {key: old_scale(boxes) for key, boxes in by_item.items()}
        for num, raw in enumerate(source["boxes"]):
            key = raw.get("attributeIndex")
            try:
                gender, age, index, association = reviewed_traits({}, raw, source.get("attributes"))
            except ValueError as error:
                items[species_id, num] = (raw, None, str(error), 0)
                continue
            label = {"species_id": species_id, "species": species, "box_index": num, "gender": gender,
                     "age": age, "attribute_index": index, "association_evidence": association}
            items[species_id, num] = (raw, label, reason, scales[key if type(key) is int else None])
    return items, unboxed


def prepare_resource(row, archive, video_refs, names, aliases):
    source = row["approval_header"]
    kind, sha = source["type"], source["media_sha256"]
    severe = set(row["pending"]) & ARCHIVE_FAILURES
    if row["resource_key"] != resource_key(kind, source["resource_id"]):
        raise ValueError("Inventory resource key differs from the source ID")
    if not severe:
        if not local_child(archive, row["source_file"]).is_file():
            severe.add("archive_media_missing_at_path")
        if not local_child(archive, row["bundle_path"]).is_file():
            severe.add("archive_immutable_bundle_missing")
    geometry = None
    if kind == "PHOTO":
        w, h = row["resource_dimensions"]
        orientation = row["exif_orientation"]
        if orientation is None:
            orientation = 1
        if any(type(side) is not int or side < 10 for side in (w, h)) or orientation not in range(9):
            severe.add("unknown_photo_geometry")
        else:
            geometry = (w, h, orientation)
    items, unboxed = annotated_boxes(row, names, aliases)
    frames = []
    for frame in row["source_frames"]:
        number = frame["frame_id"]
        raw_refs = frame["source_box_refs"]
        issues = set(severe)
        verified = (video_refs.get(sha, {}).get(number) if kind == "VIDEO" else
                    ((geometry[1], geometry[0]) if geometry[2] in (5, 6, 7, 8) else geometry[:2],
                     "archive_photo_geometry", None, None) if geometry else None)
        if not raw_refs:
            issues.add("no_source_boxes")
        elif kind == "PHOTO" and unboxed:
            issues.add("photo_species_without_target_box")
        elif verified is None:
            issues.add("no_verified_decoded_frame_geometry")
        proposal = {"frame_id": number, "source_box_count": len(raw_refs)}
        if not issues and verified:
            size, reference, recovered, recovered_sha = verified
            overlays = []
            for ref in raw_refs:
                raw, label, reason, scale = items[ref["species_id"], ref["box_index"]]
                if reason:
                    issues.add(reason)
                    continue
                options = projections(raw, kind, size, geometry, scale)
                if not options:
                    issues.add("no_in_bounds_geometry_projection")
                    continue
                overlays.append({**label, "projections": options})
            if not issues:
                proposal.update(display_size=size, geometry_evidence=reference, boxes=overlays)
                if recovered:
                    proposal.update(recovered_jpeg=recovered, recovered_jpeg_sha256=recovered_sha)
        proposal["status"] = "needs_picture_review" if not issues else "source_review_needed"
        if issues:
            proposal["reasons"] = sorted(issues)
        frames.append(proposal)
    if not frames:
        severe.add("no_located_source_boxes")
    return {
        **source, "resource_key": row["resource_key"], "source_file": row["source_file"],
        "bundle_path": row["bundle_path"], "monitor_unit": row["monitor_unit"],
        "captured_at": row["captured_at"], "photo_geometry": geometry, "frames": frames,
        "unboxed_species_ids": unboxed, "unlocated_source_boxes": row["unlocated_source_boxes"],
        "resource_reasons": sorted(severe),
    }


def prepare(args, stage):
    seal, inventory = sealed_input(args.inventory, "review-requests.jsonl.gz", "review_requests_prepared")
    if not seal["source_run"] or seal["source_run"][1] != "complete":
        raise ValueError("Whole-archive review requires a settled annotation snapshot")
    _, decoded = sealed_input(args.decoded, "decoded-frame-review-evidence.jsonl.gz",
                              "annotation_reference_review_index_checked")
    references = frame_references(decoded, args.prefix, args.segment)
    registry, _, _ = load_registry(args.registry)
    names = {row["species"] for row in registry}
    aliases = expert_aliases(args.expert_aliases)
    (stage / "plan").mkdir()
    seen, counts, reasons = set(), Counter(), Counter()
    shards = [stage / "plan" / f"{i:02x}.jsonl.gz" for i in range(args.shards)]
    with ExitStack() as stack:
        writers = [stack.enter_context(gzip.open(path, "wt", encoding="utf-8", compresslevel=1))
                   for path in shards]
        for row in records(inventory):
            entry = prepare_resource(row, args.archive, references, names, aliases)
            key, sha, kind = entry["resource_key"], entry["media_sha256"], entry["type"]
            if key in seen:
                raise ValueError(f"Repeated resource in the archive snapshot: {key}")
            seen.add(key)
            counts[f"{kind}:resources"] += 1
            counts[f"{kind}:source_frames"] += len(entry["frames"])
            for frame in entry["frames"]:
                counts[f"{kind}:{frame['status']}"] += 1
                reasons.update(f"{kind}:{reason}" for reason in frame.get("reasons", ()))
            reasons.update(f"{kind}:resource:{reason}" for reason in entry["resource_reasons"])
            emit(writers[int((sha or key)[:8], 16) % args.shards], entry)
            if len(seen) % 10000 == 0:
                write_json(args.out.parent / "source-review-progress.json",
                           {"at": now(), "status": "preparing_review", "counts": dict(counts), "reasons": dict(reasons)})
    for kind in ("PHOTO", "VIDEO"):
        if counts[f"{kind}:resources"] != seal["counts"][f"{kind}:resources"]:
            raise ValueError(f"Whole-archive {kind} count differs from the sealed inventory")
    if counts["VIDEO:source_frames"] != seal["counts"]["VIDEO:indexed_video_frames"]:
        raise ValueError("Whole-archive marked frames differ from the sealed inventory")
    write_json(stage / "receipt.json", {
        "status": "whole_archive_review_prepared", "at": now(), "source_run": seal["source_run"],
        "inventory_sha256": seal["files"][inventory.name], "decoded_frame_evidence_sha256": checksum(decoded),
        "registry_sha256": checksum(args.registry), "shards": args.shards, "counts": dict(counts),
        "reasons": dict(reasons), "files": {str(path.relative_to(stage)): checksum(path) for path in shards},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "inventory", "decoded", "registry", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, action="append", default=[])
    parser.add_argument("--segment", type=Path, action="append", default=[])
    parser.add_argument("--expert-aliases", type=Path, nargs="*", default=[])
    parser.add_argument("--shards", type=int, default=64)
    args = parser.parse_args()
    args.archive, args.out = args.archive.resolve(), args.out.resolve()
    if args.archive == args.out or args.archive in args.out.parents:
        parser.error("Review output must be outside the source archive")
    if not 1 <= args.shards <= 256:
        parser.error("--shards must be between 1 and 256")
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as directory:
        stage = Path(directory)
        prepare(args, stage)
        stage.rename(args.out)
    print((args.out / "receipt.json").read_text(), end="")


if __name__ == "__main__":
    main()
