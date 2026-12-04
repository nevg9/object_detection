#!/usr/bin/env python3
"""Stage approved video frames beside the archive, without moving the originals."""

import argparse
import gzip
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from pbiomon_freeze_dataset import index, version, video_frames
from pbiomon_legacy_partitions import emit, records
from pbiomon_train import check_file, checksum, write_json


def export(archive, approvals, stage, heldout_only=False):
    approvals_sha = checksum(approvals)
    manifest = stage / "frame-index.jsonl.gz"
    seen = set()
    count = 0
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
                images, times = video_frames(source, frames, Path(temporary), time_basis=basis)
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
                    emit(stream, {
                        "resource_id": review["resource_id"], "media_sha256": review["media_sha256"],
                        "bundle_sha256": review["bundle_sha256"], "frame_id": n, "display_size": frame["display_size"],
                        "decoded_timestamp_ms": times[n], "jpeg_path": str(relative), "jpeg_sha256": checksum(target),
                    })
                    count += 1
            after = source.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError(f"Original video changed during staging: {key}")
    check_file(approvals, approvals_sha)
    write_json(stage / "receipt.json", {
        "status": "archive_video_frames_staged", "archive_reviews_sha256": approvals_sha,
        "source_video_count": len(seen), "frame_count": count, "files": {manifest.name: checksum(manifest)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-only", action="store_true",
                        help="Stage evaluation frames when training uses separately prepared media")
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
        export(archive, args.accepted.resolve(), stage, heldout_only=args.heldout_only)
        stage.rename(output)


if __name__ == "__main__":
    main()
