#!/usr/bin/env python3
"""Pack approved archive inputs in restartable groups without copying original videos."""

import argparse
from collections import Counter
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile

from pbiomon_freeze_dataset import prepared_training_index, staged_video_index, staged_video_inputs, version
from pbiomon_legacy_partitions import records
from pbiomon_train import check_file, checksum, write_json


def pack(args, output):
    approvals = args.collected / "accepted-archive.jsonl"
    approval_seal = json.loads((args.collected / "receipt.json").read_bytes())
    if approval_seal["status"] != "full_archive_reviews_collected":
        raise ValueError("Archive labels need a completed collection receipt")
    check_file(approvals, approval_seal["files"][approvals.name])
    approved_sha = approval_seal["files"][approvals.name]
    training = prepared_training_index(args.prepared / "receipt.json",
                                       args.prepared / "training-media.jsonl.gz", approved_sha)
    holdout_inputs = staged_video_inputs(args.heldout_frames)
    heldout = staged_video_index(holdout_inputs, approved_sha)
    shards = output / "parts"
    shards.mkdir()
    files, counts = set(), Counter()
    parts = {char: [] for char in "0123456789abcdef"}
    parts["metadata"] = []

    def retain(source, relative, part, expected=None):
        relative = str(relative)
        if relative in files:
            return
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, path, follow_symlinks=False)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            expected = expected or checksum(source)
            shutil.copyfile(source, path, follow_symlinks=False)
            check_file(path, expected)
        files.add(relative)
        parts[part].append((relative, path.stat().st_size))

    for name in ("receipt.json", "accepted-archive.jsonl", "approved-classes.json", "review-dispositions.jsonl.gz"):
        source = args.collected / name
        if name != "receipt.json":
            check_file(source, approval_seal["files"][name])
        retain(source, f"approvals/{name}", "metadata")
    for name in ("receipt.json", "training-media.jsonl.gz"):
        retain(args.prepared / name, f"prepared/{name}", "metadata")
    for name in ("receipt.json", "frame-index.jsonl.gz"):
        retain(args.heldout_frames / name, f"heldout-video/{name}", "metadata")

    for review in records(approvals, compressed=False):
        key, relative, bundle, original, raw, _, _ = version(args.archive, review)
        retain(bundle, Path("archive") / relative, key[0])
        if review["split"] == "train":
            for frame in review["frames"]:
                identity = key, review["bundle_sha256"], review["media_sha256"], frame["frame_id"]
                item = training[identity]
                path = check_file(item["path"], item["sha256"])
                retain(path, Path("prepared") / path.relative_to(args.prepared), key[0], item["sha256"])
        elif review["type"] == "PHOTO":
            sha = review["media_sha256"]
            check_file(original, sha)
            retain(original, Path("archive") / raw["file"]["path"], key[0], sha)
        else:
            sha = review["media_sha256"]
            for frame in review["frames"]:
                identity = key, review["bundle_sha256"], frame["frame_id"]
                item = heldout[sha][identity]
                path = check_file(item["jpeg"], item["jpeg_sha256"])
                retain(path, Path("heldout-video") / path.relative_to(args.heldout_frames), key[0], item["jpeg_sha256"])
        counts[f"{review['split']}:{review['type']}"] += len(review["frames"])
    if dict(counts) != approval_seal["counts"]:
        raise ValueError("Prepared package counts differ from the reviewed data")
    catalog = {}
    for part, items in parts.items():
        listing = shards / f"{part}.nul"
        listing.write_bytes(b"".join((name + "\0").encode("utf-8") for name, _ in sorted(items)))
        catalog[part] = {"files": len(items), "bytes": sum(size for _, size in items),
                         "request_sha256": checksum(listing)}
    write_json(output / "receipt.json", {
        "status": "reviewed_archive_package_ready", "approval_sha256": approved_sha,
        "approval_receipt_sha256": checksum(args.collected / "receipt.json"),
        "source_counts": dict(counts), "file_count": len(files),
        "original_video_count_sent": 0, "parts": catalog,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "collected", "prepared", "heldout-frames", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("archive", "collected", "prepared", "heldout_frames", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if args.out == args.archive or args.archive in args.out.parents:
        parser.error("Only derived inputs may be written to the requested package")
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as temp:
        stage = Path(temp)
        pack(args, stage)
        stage.rename(args.out)
    print((args.out / "receipt.json").read_text(), end="")


if __name__ == "__main__":
    main()
