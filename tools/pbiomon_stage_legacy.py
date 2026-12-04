#!/usr/bin/env python3
"""Stream legacy photos selected by a partition receipt into a read-only media cache."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import fcntl
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile

from pbiomon_legacy_partitions import emit, records
from pbiomon_train import check_file, checksum, local_child, write_json


LAYOUT = "pbiomon-legacy-jpeg-by-sha256-v1"


def media_key(value):
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("Invalid media SHA256")
    return value


def image_path(cache, sha):
    media_key(sha)
    path = cache / "objects" / sha[:2] / (sha + ".jpg")
    if path.resolve() != path:
        raise ValueError(f"Cached images must use their managed paths: {path}")
    return path


def ready_image(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o400:
        raise ValueError(f"Cached image is not an owner-only read-only file: {path}")
    return True


def check_cache(cache):
    if json.loads((cache / "layout.json").read_bytes()) != {"layout": LAYOUT}:
        raise ValueError(f"Unexpected media-cache layout: {cache}")
    return cache


def candidates(folder, wanted=None):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if receipt["status"] != "candidate_partitions":
        raise ValueError("Legacy partitions have not completed")
    name = "legacy-partitions.jsonl.gz"
    manifest = check_file(folder / name, receipt["files"][name])
    selected = None
    if wanted is not None:
        selected = {media_key(row) for row in wanted.read_text(encoding="ascii").splitlines() if row}
    entries = {}
    for row in records(manifest):
        if row["decision"] not in ("training_candidate", "regression_candidate"):
            continue
        sha = media_key(row["sha256"])
        if selected is not None and sha not in selected:
            continue
        split = row["historical_split"]
        if split not in ("train", "test") or sha in entries:
            raise ValueError("Unexpected legacy split or duplicate content in the partition receipt")
        entries[sha] = Path(split) / "images" / Path(row["image"]).name
    if selected is not None and selected != entries.keys():
        raise ValueError("Requested image is outside the verified legacy partitions")
    return entries


def fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_cached_images(entries, cache, output, partition_sha, workers):
    """Read and verify the complete managed cache before the archive inputs are ready."""
    output.mkdir(mode=0o700, exist_ok=False)
    manifest = output / "verified-legacy-media.jsonl.gz"
    manifest_partial = manifest.with_name("verified-legacy-media.partial.jsonl.gz")

    def verify(sha):
        path = image_path(cache, sha)
        if not ready_image(path):
            raise FileNotFoundError(f"Partition image is absent from the media cache: {path}")
        before = fingerprint(path.stat())
        check_file(path, sha)
        if fingerprint(path.stat()) != before:
            raise ValueError(f"Historical image changed during verification: {path}")
        return {"sha256": sha, "fingerprint": before}

    source = iter(entries)
    checked = total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, gzip.open(
        manifest_partial, "wt", encoding="utf-8", compresslevel=1,
    ) as stream:
        while batch := list(islice(source, 2048)):
            for row in pool.map(verify, batch):
                emit(stream, row)
                total_bytes += row["fingerprint"][2]
                checked += 1
            write_json(output / "progress.json", {"checked": checked, "images": len(entries), "bytes": total_bytes})
    manifest_partial.rename(manifest)
    write_json(output / "receipt.json", {
        "status": "legacy_media_verified", "cache": str(cache), "partitions_sha256": partition_sha,
        "images": checked, "bytes": total_bytes, "files": {manifest.name: checksum(manifest)},
    })


def load_verified_cache(cache, receipt, manifest, partition_sha, manifest_sha):
    seal = json.loads(receipt.read_bytes())
    if (seal["status"] != "legacy_media_verified" or seal["cache"] != str(cache)
            or seal["partitions_sha256"] != partition_sha or seal["files"][manifest.name] != manifest_sha):
        raise ValueError("Verified media receipt does not match this cache and legacy partition")
    entries = {media_key(row["sha256"]): tuple(row["fingerprint"]) for row in records(manifest)}
    if len(entries) != seal["images"] or sum(row[2] for row in entries.values()) != seal["bytes"]:
        raise ValueError("Verified legacy media totals disagree with the receipt")
    return entries


def link_cached_image_with_fingerprint(source, destination, expected_sha, verified):
    if not ready_image(source):
        raise FileNotFoundError(f"Verified historical image is missing from the media cache: {source}")
    before = fingerprint(source.lstat())
    os.link(source, destination, follow_symlinks=False)
    after = fingerprint(destination.lstat())
    # Creating a hard link updates ctime. The inode and content metadata still have to match.
    if verified is not None and verified.get(expected_sha) == before and before[:4] == after[:4]:
        return expected_sha, after
    actual = checksum(destination)
    if fingerprint(destination.lstat()) != after:
        raise ValueError(f"Historical image changed while being frozen: {destination}")
    return actual, after


def link_cached_image(source, destination, expected_sha, verified):
    return link_cached_image_with_fingerprint(source, destination, expected_sha, verified)[0]


def pack(entries, legacy_root, output):
    with tarfile.open(mode="w|", fileobj=output) as stream:
        for sha, relative in entries.items():
            source = local_child(legacy_root, relative)
            with source.open("rb") as file:
                info = tarfile.TarInfo(sha + ".jpg")
                info.size = os.fstat(file.fileno()).st_size
                info.mode = 0o400
                stream.addfile(info, file)


def receive_file(cache, stream, member, sha):
    target = image_path(cache, sha)
    if ready_image(target):
        check_file(target, sha)
        return "reused"
    target.parent.mkdir(parents=True, exist_ok=True)
    with stream.extractfile(member) as received:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".photo-", delete=False) as temp:
            pathname = Path(temp.name)
            result = hashlib.sha256()
            try:
                while block := received.read(1024**2):
                    result.update(block)
                    temp.write(block)
                if result.hexdigest() != sha:
                    raise ValueError(f"Transmitted image differs from its verified digest: {sha}")
                temp.flush()
                os.fsync(temp.fileno())
                os.fchmod(temp.fileno(), 0o400)
                pathname.replace(target)
            finally:
                pathname.unlink(missing_ok=True)
    return "stored"


def receive(entries, cache, input_stream, *, stop_after_file=None):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".receive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (cache / "layout.json").exists():
            if any(path.name != ".receive.lock" for path in cache.iterdir()):
                raise ValueError("Use a dedicated directory for the legacy media cache")
            write_json(cache / "layout.json", {"layout": LAYOUT})
        check_cache(cache)
        seen = set()
        counts = Counter()
        with tarfile.open(mode="r|", fileobj=input_stream) as stream:
            for member in stream:
                if not member.isreg() or not member.name.endswith(".jpg"):
                    raise ValueError("The legacy media stream accepts regular JPEG files only")
                sha = media_key(member.name[:-4])
                if sha not in entries or sha in seen:
                    raise ValueError(f"Unexpected or repeated photo in the media stream: {sha}")
                counts[receive_file(cache, stream, member, sha)] += 1
                seen.add(sha)
                if stop_after_file is not None and len(seen) < len(entries) and stop_after_file():
                    return counts
        if seen != entries.keys():
            raise ValueError(f"The media stream ended with {len(entries) - len(seen)} selected photos missing")
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    send = modes.add_parser("pack")
    send.add_argument("--legacy-root", type=Path, required=True)
    arrive = modes.add_parser("receive")
    missing = modes.add_parser("missing")
    verify = modes.add_parser("verify", help="Hash the managed legacy media ahead of dataset freezing")
    verify.add_argument("--out", type=Path, required=True)
    verify.add_argument("--workers", type=int, default=8)
    for mode in (send, arrive, missing, verify):
        mode.add_argument("--legacy-partitions", type=Path, required=True)
    for mode in (send, arrive, missing):
        mode.add_argument("--wanted", type=Path, help="Optional text list of SHA256 values to transfer")
    for mode in (arrive, missing, verify):
        mode.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    partition_receipt = args.legacy_partitions / "receipt.json"
    partition_sha = checksum(partition_receipt) if args.mode == "verify" else None
    entries = candidates(args.legacy_partitions, getattr(args, "wanted", None))
    if args.mode == "pack":
        pack(entries, args.legacy_root.resolve(), sys.stdout.buffer)
    elif args.mode == "receive":
        print(json.dumps(receive(entries, args.cache.resolve(), sys.stdin.buffer)))
    elif args.mode == "verify":
        if args.workers < 1:
            parser.error("--workers must be positive")
        check_file(partition_receipt, partition_sha)
        verify_cached_images(entries, check_cache(args.cache.resolve()), args.out.resolve(), partition_sha, args.workers)
    else:
        cache = args.cache.resolve()
        if cache.exists():
            check_cache(cache)
        for sha in entries:
            if not ready_image(image_path(cache, sha)):
                print(sha)


if __name__ == "__main__":
    main()
