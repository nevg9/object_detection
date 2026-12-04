#!/usr/bin/env python3
"""Send verified archive review views, keeping the original media at the archive."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageOps

from pbiomon_legacy_partitions import emit, records
from pbiomon_train import TRAIN_IMAGE_SIZE, check_file, checksum, local_child, write_json


BOX_RESAMPLE = getattr(Image, "Resampling", Image).BOX


def image_payload(image):
    image.thumbnail((TRAIN_IMAGE_SIZE, TRAIN_IMAGE_SIZE))
    with BytesIO() as output:
        image.save(output, "JPEG", quality=91)
        jpeg = output.getvalue()
    return {
        "view_size": image.size, "view_sha256": hashlib.sha256(jpeg).hexdigest(),
        "gray16": image.convert("L").resize((16, 16), BOX_RESAMPLE).tobytes().hex(),
        "jpeg": base64.b64encode(jpeg).decode("ascii"),
    }


def reference(row, frame):
    return {
        "resource_key": row["resource_key"], "type": row["type"], "resource_id": row["resource_id"],
        "media_sha256": row["media_sha256"], "bundle_sha256": row["bundle_sha256"],
        "bundle_path": row["bundle_path"], "source_file": row["source_file"],
        "monitor_unit": row["monitor_unit"], "captured_at": row["captured_at"],
        "split": row["split"], "frame_id": frame["frame_id"], "display_size": frame["display_size"],
        "geometry_evidence": frame["geometry_evidence"], "boxes": frame["boxes"],
    }


def pending_frames(rows, missing):
    return [
        {"type": "unavailable_view", "reason": missing,
         "resource_key": row["resource_key"], "split": row["split"], "frame_id": frame["frame_id"]}
        for row in rows for frame in row["frames"] if frame["status"] == "needs_picture_review"
    ]


def photo_views(source, rows):
    with Image.open(source) as raw:
        encoded_size = (*raw.size, raw.getexif().get(274, 1))
        image = ImageOps.exif_transpose(raw).convert("RGB")
    rgb = hashlib.sha256()
    rgb.update(f"{image.width}x{image.height}:RGB\0".encode("ascii"))
    rgb.update(image.tobytes())
    payload = image_payload(image)
    views = []
    for row in rows:
        for frame in row["frames"]:
            if frame["status"] != "needs_picture_review":
                continue
            if tuple(row["photo_geometry"]) != encoded_size:
                views.append({"type": "unavailable_view", "resource_key": row["resource_key"], "frame_id": None,
                              "reason": "decoded_photo_geometry_differs"})
            else:
                views.append({"type": "view", **payload, "displayed_rgb_sha256": rgb.hexdigest(),
                              "references": [reference(row, frame)]})
    # One inference for each exact displayed photo, even when the archive has
    # multiple resources pointing at the same media bytes.
    approved_inputs = [item for item in views if item["type"] == "view"]
    if approved_inputs:
        first = approved_inputs[0]
        first["references"] = [entry for item in approved_inputs for entry in item["references"]]
        return [first, *(item for item in views if item["type"] != "view")]
    return views


def export_preview_frames(source, requested, stage):
    expression = stage / "filter.txt"
    selection = "+".join(f"eq(n\\,{n})" for n in requested)
    expression.write_text(
        f"select={selection},scale={TRAIN_IMAGE_SIZE}:{TRAIN_IMAGE_SIZE}:force_original_aspect_ratio=decrease",
        encoding="ascii",
    )
    run = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(source),
        "-map", "0:v:0", "-an", "-filter_threads", "1", "-filter_script:v", str(expression),
        "-vsync", "0", "-frames:v", str(len(requested)), "-q:v", "2", "-threads", "1", "-start_number", "0",
        str(stage / "frame-%08d.jpg"),
    ], capture_output=True, timeout=240)
    images = sorted(stage.glob("frame-*.jpg"))
    if run.returncode or len(images) != len(requested):
        return {}
    return dict(zip(requested, images))


def video_views(source, rows, work):
    frame_refs = defaultdict(list)
    recovered = {}
    for row in rows:
        for frame in row["frames"]:
            if frame["status"] != "needs_picture_review":
                continue
            n = frame["frame_id"]
            frame_refs[n].append(reference(row, frame))
            if frame.get("recovered_jpeg"):
                recovered[n] = (frame["recovered_jpeg"], frame["recovered_jpeg_sha256"])
    requested = sorted(frame_refs.keys() - recovered.keys())
    views = []
    with tempfile.TemporaryDirectory(prefix="video-", dir=work) as temp:
        temporary = Path(temp)
        decoded = export_preview_frames(source, requested, temporary) if requested else {}
        for n, references in sorted(frame_refs.items()):
            try:
                if n in recovered:
                    path, sha = recovered[n]
                    frame_path = check_file(Path(path), sha)
                else:
                    frame_path = decoded[n]
                with Image.open(frame_path) as frame_image:
                    image = frame_image.convert("RGB")
                w, h = image.size
                for item in references:
                    sw, sh = item["display_size"]
                    if abs(h * sw / sh - w) > 2:
                        raise ValueError("Preview display orientation differs from the reference")
            except (KeyError, OSError, ValueError):
                views.extend({"type":"unavailable_view", "resource_key": item["resource_key"], "frame_id": n,
                              "reason":"video_frame_could_not_be_replayed"} for item in references)
                continue
            views.append({"type":"view", **image_payload(image), "references": references})
    return views


def process(archive, rows, work, cross_split):
    if cross_split:
        return pending_frames(rows, "same_original_spans_proposed_splits")
    first = rows[0]
    try:
        source = check_file(local_child(archive, first["source_file"]), first["media_sha256"])
        return photo_views(source, rows) if first["type"] == "PHOTO" else video_views(source, rows, work)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return pending_frames(rows, "source_media_integrity_or_decode_failed")


def review_plan(args):
    seal_path = args.review / "receipt.json"
    seal = json.loads(seal_path.read_bytes())
    if seal["status"] != "whole_archive_review_prepared":
        raise ValueError("Source review plan is not ready")
    relative = f"plan/{args.shard:02x}.jsonl.gz"
    source = check_file(args.review / relative, seal["files"][relative])
    design = json.loads(args.splits.read_bytes())
    roles = {unit: role for role, units in design.items() for unit in units}
    groups = defaultdict(list)
    source_roles = defaultdict(set)
    for row in records(source):
        row["split"] = roles.get(row["monitor_unit"], "train")
        identity = (row["type"], row["media_sha256"])
        source_roles[identity].add(row["split"])
        pending = sum(frame["status"] == "needs_picture_review" for frame in row["frames"])
        if pending:
            groups[identity].append(row)
    accepted_roles = {"all": {"train", "val", "test"}, "training": {"train"}, "heldout": {"val", "test"}}[args.scope]
    work = []
    n_refs = 0
    for identity, rows in groups.items():
        wanted = [row for row in rows if row["split"] in accepted_roles]
        if wanted:
            work.append((wanted, len(source_roles[identity]) > 1))
            n_refs += sum(f["status"] == "needs_picture_review" for row in wanted for f in row["frames"])
    return {
        "type": "header", "shard": args.shard, "scope": "full_archive_media_views", "partition_scope": args.scope,
        "review_receipt_sha256": checksum(seal_path), "review_shard_sha256": seal["files"][relative],
        "split_plan_sha256": checksum(args.splits), "candidate_refs": n_refs,
    }, work


def media_views(args, jobs):
    batches = iter(jobs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        def decode(job):
            return process(args.archive, job[0], args.work, job[1])

        while batch := list(islice(batches, args.workers)):
            yield from pool.map(decode, batch)


def review_media(args, pipe, keep_independent=False):
    header, work = review_plan(args)
    counts = Counter()
    if not keep_independent:
        emit(pipe, header)
    for views in media_views(args, work):
        for view in views:
            counts[view["type"]] += 1
            counts["accounted_refs"] += len(view["references"]) if view["type"] == "view" else 1
            if keep_independent and view["type"] == "view":
                sha = view["view_sha256"]
                target = Path("views") / sha[:2] / f"{sha}.jpg"
                path = args.work / target
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.is_file():
                    path.write_bytes(base64.b64decode(view["jpeg"], validate=True))
                for entry in view["references"]:
                    emit(pipe, {**entry, "status": "independent_review_needed", "view_path": str(target),
                                "view_sha256": sha, "view_size": view["view_size"],
                                "photo_identity": view.get("displayed_rgb_sha256"), "gray16": view["gray16"]})
            else:
                emit(pipe, view)
        counts["originals"] += 1
        if counts["originals"] % 100 == 0:
            write_json(args.work / "source-progress.json", dict(counts))
            pipe.flush()
    if counts["accounted_refs"] != header["candidate_refs"]:
        raise ValueError("Media review did not cover all planned references in the shard")
    if not keep_independent:
        emit(pipe, {"type": "complete", "counts": dict(counts)})
    write_json(args.work / "source-progress.json", dict(counts))
    return header, counts


def replay_heldout_views(args, pipe):
    """Reuse source-verified previews as candidates for training quality checks."""
    source_receipt = args.review / "receipt.json"
    source = json.loads(source_receipt.read_bytes())
    if source["status"] != "whole_archive_review_prepared":
        raise ValueError("The source review is not sealed")
    shard = args.saved_heldout_views / f"{args.shard:02x}"
    seal_path = shard / "receipt.json"
    seal = json.loads(seal_path.read_bytes())
    parent = seal["input"]
    if (seal["status"] != "independent_review_views_prepared"
            or parent["partition_scope"] != "heldout" or parent["shard"] != args.shard
            or parent["review_receipt_sha256"] != checksum(source_receipt)
            or parent["split_plan_sha256"] != checksum(args.splits)
            or parent["review_shard_sha256"] != source["files"][f"plan/{args.shard:02x}.jsonl.gz"]):
        raise ValueError("Saved views belong to a different source shard or split plan")
    listing = shard / "independent-review.jsonl.gz"
    check_file(listing, seal["files"][listing.name])
    emit(pipe, {**parent, "partition_scope": "training", "saved_heldout_receipt_sha256": checksum(seal_path)})
    counts = Counter()
    preview_fields = {"status", "view_path", "view_sha256", "view_size", "gray16", "photo_identity"}
    for row in records(listing):
        if row.get("type") == "unavailable_view":
            emit(pipe, {**row, "split": "train"})
            counts["unavailable_view"] += 1
        else:
            if row["status"] != "independent_review_needed" or row["split"] not in ("val", "test"):
                raise ValueError("Expected a held-out source preview awaiting picture review")
            path = local_child(shard, row["view_path"])
            jpeg = path.read_bytes()
            if hashlib.sha256(jpeg).hexdigest() != row["view_sha256"]:
                raise ValueError(f"Saved preview bytes changed: {path}")
            entry = {key: value for key, value in row.items() if key not in preview_fields}
            emit(pipe, {"type": "view", "view_size": row["view_size"], "view_sha256": row["view_sha256"],
                        "gray16": row["gray16"], "displayed_rgb_sha256": row["photo_identity"],
                        "jpeg": base64.b64encode(jpeg).decode("ascii"), "references": [{**entry, "split": "train"}]})
            counts["view"] += 1
        counts["accounted_refs"] += 1
        if counts["accounted_refs"] % 1000 == 0:
            write_json(args.work / "source-progress.json", dict(counts))
    if counts["accounted_refs"] != parent["candidate_refs"] or counts["accounted_refs"] != seal["counts"]["accounted_refs"]:
        raise ValueError("Saved views did not cover all formerly held-out references")
    write_json(args.work / "source-progress.json", dict(counts))
    emit(pipe, {"type": "complete", "counts": dict(counts)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "review", "splits", "work"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scope", choices=("all", "training", "heldout"), default="all")
    parser.add_argument("--saved-heldout-views", type=Path)
    parser.add_argument("--keep-independent", action="store_true",
                        help="Write independent review views and their provenance on the archive host")
    args = parser.parse_args()
    if args.keep_independent and args.scope != "heldout":
        parser.error("--keep-independent requires --scope heldout")
    if args.saved_heldout_views and args.scope != "training":
        parser.error("--saved-heldout-views requires --scope training")
    args.archive, args.review, args.work = args.archive.resolve(), args.review.resolve(), args.work.resolve()
    os.umask(0o077)
    args.work.mkdir(parents=True, exist_ok=False)
    if args.keep_independent:
        target = args.work / "independent-review.jsonl.gz"
        with gzip.open(target, "wt", encoding="utf-8", compresslevel=1) as pipe:
            header, counts = review_media(args, pipe, keep_independent=True)
        write_json(args.work / "receipt.json", {"status": "independent_review_views_prepared", "input": header,
                   "counts": dict(counts), "files": {target.name: checksum(target)}})
    else:
        with gzip.open(sys.stdout.buffer, "wt", encoding="utf-8", compresslevel=1) as pipe:
            if args.saved_heldout_views:
                args.saved_heldout_views = args.saved_heldout_views.resolve()
                replay_heldout_views(args, pipe)
            else:
                review_media(args, pipe)


if __name__ == "__main__":
    main()
