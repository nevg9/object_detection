#!/usr/bin/env python3
"""Prepare lossless, loader-size archive training media with original identity evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import islice
import os
from pathlib import Path
import subprocess
import tempfile

import cv2

from pbiomon_freeze_dataset import (
    training_frame_size, training_photo, version, write_lossless_training_frame,
    verified_prefix_index, verified_prefix_inputs, verified_segment_index, verified_segment_inputs,
)
from pbiomon_legacy_partitions import emit, records
from pbiomon_train import check_file, checksum, compact_training_video_settings, write_json


def recovery_images(args):
    result = {}
    for roots, inputs, load in (
        (args.prefix, verified_prefix_inputs, verified_prefix_index),
        (args.segment, verified_segment_inputs, verified_segment_index),
    ):
        for root in roots:
            for sha, frames in load(inputs(root)).items():
                for (_, _, n), row in frames.items():
                    proof = row["jpeg"], row["jpeg_sha256"]
                    previous = result.setdefault((sha, n), proof)
                    if previous[1] != proof[1]:
                        raise ValueError(f"Verified recovery images disagree for frame {n} in {sha}")
    return result


def extract(source, numbers, folder):
    expression = folder / "frames.filter"
    expression.write_text("select=" + "+".join(f"eq(n\\,{n})" for n in numbers), encoding="ascii")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(source),
        "-map", "0:v:0", "-filter_threads", "1", "-filter_script:v", str(expression), "-vsync", "0",
        "-frames:v", str(len(numbers)), "-q:v", "2", "-threads", "1", "-start_number", "0",
        str(folder / "frame-%08d.jpg"),
    ], capture_output=True, check=True, timeout=300)
    paths = sorted(folder.glob("frame-*.jpg"))
    if len(paths) != len(numbers):
        raise ValueError(f"Decoded frame IDs changed for {source}")
    return dict(zip(numbers, paths))


def media_rows(archive, stage, approval, recovered):
    key, _, _, source, _, _, _ = version(archive, approval)
    sha = approval["media_sha256"]
    before = source.stat()
    check_file(source, sha)
    frames = {row["frame_id"]: row for row in approval["frames"]}
    if len(frames) != len(approval["frames"]) or not frames:
        raise ValueError(f"Repeated or empty source frames: {key}")
    with tempfile.TemporaryDirectory(prefix="source-", dir=stage) as directory:
        work = Path(directory)
        if approval["type"] == "PHOTO":
            original = work / "photo.jpg"
            if set(frames) != {None}:
                raise ValueError(f"Photo approval must contain one image: {key}")
            training_photo(source, original, frames[None]["display_size"])
            images = {None: original}
        else:
            images = {}
            for n in frames:
                if proof := recovered.get((sha, n)):
                    images[n] = check_file(*proof)
            missing = sorted(frames.keys() - images.keys())
            if missing:
                images.update(extract(source, missing, work))
        rows = []
        for n, approved in frames.items():
            suffix = "photo.webp" if n is None else f"{n:08d}.webp"
            relative = Path("media") / key[:2] / key / suffix
            packed = stage / relative
            packed.parent.mkdir(parents=True, exist_ok=True)
            display_size = tuple(approved["display_size"])
            size = training_frame_size(display_size)
            if min(size) < 10:
                size = display_size
            image = images[n]
            write_lossless_training_frame(image, packed, display_size, size)
            packed.chmod(0o400)
            rows.append({
                "type": approval["type"], "resource_id": approval["resource_id"], "media_sha256": sha,
                "bundle_sha256": approval["bundle_sha256"], "frame_id": n, "display_size": display_size,
                "stored_size": size, "webp_path": str(relative), "webp_sha256": checksum(packed),
                "reference_jpeg_sha256": checksum(image),
            })
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f"Original archive media changed during preparation: {key}")
        return rows


def export(args, output):
    approved_sha = checksum(args.accepted)
    recovered = recovery_images(args)
    index = output / "training-media.jsonl.gz"
    cv2.setNumThreads(1)
    review = (r for r in records(args.accepted, compressed=args.accepted.suffix == ".gz") if r["split"] == "train")
    with ThreadPoolExecutor(max_workers=args.workers) as pool, gzip.open(
        index, "wt", encoding="utf-8", compresslevel=1,
    ) as stream:
        def pack(row):
            return media_rows(args.archive, output, row, recovered)

        count = 0
        last_progress = 0
        while batch := list(islice(review, args.workers)):
            for rows in pool.map(pack, batch):
                for row in rows:
                    emit(stream, row)
                    count += 1
            if count - last_progress >= 1000:
                write_json(output / "progress.json", {"status": "preparing_training_media", "samples_written": count})
                last_progress = count
    check_file(args.accepted, approved_sha)
    write_json(output / "receipt.json", {
        "status": "archive_training_media_staged",
        "archive_reviews_sha256": approved_sha, "sample_count": count,
        "settings": compact_training_video_settings(), "files": {index.name: checksum(index)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "accepted", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, action="append", default=[])
    parser.add_argument("--segment", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.archive, args.out = args.archive.resolve(), args.out.resolve()
    if args.out == args.archive or args.archive in args.out.parents:
        parser.error("Prepared media must be outside the source archive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as directory:
        target = Path(directory)
        export(args, target)
        target.rename(args.out)


if __name__ == "__main__":
    main()
