#!/usr/bin/env python3
"""Stage approved video frames beside the archive, without moving the originals."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from pbiomon_freeze_dataset import (
    index, version, verified_prefix_index, verified_prefix_inputs,
    verified_segment_index, verified_segment_inputs, video_frames,
)
from pbiomon_legacy_partitions import emit, records
from pbiomon_train import check_file, checksum, write_json


def source_recoveries(root, prefixes=(), segments=()):
    """Read authenticated recovered JPEG references from a source review or prefix/segment indices."""
    recovered = {}
    source_review_sha = None
    if root is not None:
        receipt = root / "receipt.json"
        seal = json.loads(receipt.read_bytes())
        if seal["status"] != "whole_archive_review_prepared":
            raise ValueError("A sealed source review plan is required to reuse recovered frames")
        for shard in range(seal["shards"]):
            name = f"plan/{shard:02x}.jsonl.gz"
            for row in records(check_file(root / name, seal["files"][name])):
                if row["type"] != "VIDEO":
                    continue
                for frame in row["frames"]:
                    path = frame.get("recovered_jpeg")
                    if not path:
                        continue
                    key = row["media_sha256"], index(frame["frame_id"])
                    item = (Path(path), frame["recovered_jpeg_sha256"], tuple(frame["display_size"]))
                    earlier = recovered.setdefault(key, item)
                    if earlier[1:] != item[1:]:
                        raise ValueError("Source review records disagree on the recovered frame bytes or geometry")
        source_review_sha = checksum(receipt)
    for roots, inputs, load in (
        (prefixes or (), verified_prefix_inputs, verified_prefix_index),
        (segments or (), verified_segment_inputs, verified_segment_index),
    ):
        for folder in roots:
            for sha, frames in load(inputs(folder)).items():
                for (_, _, n), row in frames.items():
                    key = sha, index(n)
                    item = (Path(row["jpeg"]), row["jpeg_sha256"], tuple(row["size"]))
                    earlier = recovered.setdefault(key, item)
                    if earlier[1:] != item[1:]:
                        raise ValueError("Verified recovery frames disagree on bytes or geometry")
    return recovered, source_review_sha


def export(archive, approvals, stage, heldout_only=False, *, source_review=None, prefixes=(), segments=()):
    approvals_sha = checksum(approvals)
    recovered, source_review_sha = source_recoveries(source_review, prefixes=prefixes, segments=segments)
    manifest = stage / "frame-index.jsonl.gz"
    seen = set()
    count = 0
    last_progress = 0
    reused = 0
    with gzip.open(manifest, "xt", encoding="utf-8", compresslevel=1) as stream:
        for review in records(approvals, compressed=approvals.suffix == ".gz"):
            if review["type"] != "VIDEO" or (heldout_only and review["split"] == "train"):
                continue
            key, _, _, source, _, _, _ = version(archive, review)
            if key in seen:
                raise ValueError(f"Repeated staged video approval: {key}")
            seen.add(key)
            frames = review["frames"]
            if not frames or len({index(frame["frame_id"]) for frame in frames}) != len(frames):
                raise ValueError(f"Missing or repeated approved frame: {key}")
            before = source.stat()
            check_file(source, review["media_sha256"])
            basis = review.get("video_time_basis", "first_decoded_frame")
            with tempfile.TemporaryDirectory(dir=stage) as temporary:
                work = Path(temporary)
                missing = []
                images, times, references = {}, {}, {}
                for frame in frames:
                    n = frame["frame_id"]
                    proof = recovered.get((review["media_sha256"], n))
                    if proof is None:
                        missing.append(frame)
                        continue
                    path, sha, display_size = proof
                    if display_size != tuple(frame["display_size"]):
                        raise ValueError(f"Recovery geometry changed at {key} frame {n}")
                    jpeg = work / f"recovered-{n:08d}.jpg"
                    shutil.copyfile(path, jpeg)
                    check_file(jpeg, sha)
                    images[n], times[n], references[n] = jpeg, None, sha
                    reused += 1
                if missing:
                    decoded, offsets = video_frames(source, missing, work, time_basis=basis)
                    images.update(decoded)
                    times.update(offsets)
                for frame in frames:
                    n = frame["frame_id"]
                    relative = Path("frames") / key[:2] / key / f"{n:08d}.jpg"
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(images[n], target)
                    with Image.open(target) as image:
                        if (image.format != "JPEG" or image.size != tuple(frame["display_size"])
                                or image.getexif().get(274, 1) not in (0, 1)):
                            raise ValueError(f"Staged JPEG disagrees with approved frame: {key} frame {n}")
                        image.load()
                    record = {
                        "resource_id": review["resource_id"], "media_sha256": review["media_sha256"],
                        "bundle_sha256": review["bundle_sha256"], "frame_id": n, "display_size": frame["display_size"],
                        "decoded_timestamp_ms": times[n], "jpeg_path": str(relative), "jpeg_sha256": checksum(target),
                    }
                    if n in references:
                        record["recovered_jpeg_sha256"] = references[n]
                    emit(stream, record)
                    count += 1
            after = source.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError(f"Original video changed during staging: {key}")
            if count - last_progress >= 1000:
                write_json(stage / "progress.json", {"status": "staging_video_frames", "frames_written": count,
                                                    "source_videos_seen": len(seen), "verified_frames_reused": reused})
                last_progress = count
    check_file(approvals, approvals_sha)
    write_json(stage / "receipt.json", {
        "status": "archive_video_frames_staged", "archive_reviews_sha256": approvals_sha,
        "source_video_count": len(seen), "frame_count": count, "files": {manifest.name: checksum(manifest)},
        "source_review_receipt_sha256": source_review_sha, "verified_frames_reused": reused,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-only", action="store_true",
                        help="Stage evaluation frames when training uses separately prepared media")
    parser.add_argument("--source-review", type=Path,
                        help="Reuse verified recovered JPEGs from the source picture review plan")
    parser.add_argument("--prefix", type=Path, action="append", default=[],
                        help="Reuse verified prefix recovery JPEGs directly")
    parser.add_argument("--segment", type=Path, action="append", default=[],
                        help="Reuse verified later-segment recovery JPEGs directly")
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.out.resolve()
    if output == archive or archive in output.parents:
        parser.error("Staged output must be outside the archive")
    os.umask(0o077)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary)
        export(archive, args.accepted.resolve(), stage, heldout_only=args.heldout_only,
               source_review=args.source_review, prefixes=args.prefix, segments=args.segment)
        stage.rename(output)


if __name__ == "__main__":
    main()
