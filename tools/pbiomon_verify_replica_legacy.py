#!/usr/bin/env python3
"""Verify the historical image subset pre-staged on a training replica."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import fcntl
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import re

from pbiomon_legacy_partitions import emit, records
from pbiomon_stage_legacy import fingerprint, media_key, ready_image
from pbiomon_train import check_file, checksum, write_json


SPLITS = ("train", "test")
LEGACY_NAME = re.compile(r"legacy_([0-9a-f]{64})\.jpg")


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def image_catalog(names):
    result = {}
    for split in SPLITS:
        digest = hashlib.sha256()
        for name in sorted(names[split]):
            if not LEGACY_NAME.fullmatch(name):
                raise ValueError(f"Unexpected legacy image name: {name}")
            digest.update(name.encode("ascii") + b"\n")
        result[split] = {"images": len(names[split]), "names_sha256": digest.hexdigest()}
    return result


def derive_catalog(plan_path, previous):
    plan_sha = checksum(plan_path)
    plan = json.loads(plan_path.read_bytes())
    if plan["status"] != "mixed_train_test_partitioned":
        raise ValueError("The historical subset requires the sealed mixed partition")
    previous_sha = plan["previous_dataset_sha256"]
    prior_receipt = check_file(previous / "receipt.json", previous_sha)
    prior = json.loads(prior_receipt.read_bytes())
    if prior["status"] != "frozen":
        raise ValueError("The previous historical dataset is not frozen")
    partition = check_file(plan_path.with_name("legacy-holdout.jsonl"), plan["files"]["legacy-holdout.jsonl"])
    holdout = {media_key(row["sha256"]) for row in records(partition, compressed=False)}
    manifest = check_file(previous / "manifest.jsonl.gz", prior["files"]["manifest.jsonl.gz"])
    names = {split: set() for split in SPLITS}
    for row in records(manifest):
        if row["origin"] != "legacy":
            continue
        sha = media_key(row["image_sha256"])
        name = f"legacy_{sha}.jpg"
        if row["original_sha256"] != sha or PurePosixPath(row["image"]).name != name:
            raise ValueError("Historical image bytes and file identity differ in the source manifest")
        if any(name in entries for entries in names.values()):
            raise ValueError("The source manifest repeats a historical image")
        names["test" if sha in holdout else "train"].add(name)
    catalog = image_catalog(names)
    if ({split: item["images"] for split, item in catalog.items()} != plan["counts"]["legacy"]
            or len(holdout) != len(names["test"])):
        raise ValueError("The historical catalog differs from the approved split counts")
    check_file(plan_path, plan_sha)
    return {"status": "legacy_replica_catalog", "plan_sha256": plan_sha,
            "previous_dataset_sha256": previous_sha, "splits": catalog}


def replica_names(root):
    result = {}
    for split in SPLITS:
        directory = root / "images" / split
        if directory.resolve() != directory:
            raise ValueError("The replica image directory must be local")
        with os.scandir(directory) as files:
            result[split] = {entry.name for entry in files if entry.name.startswith("legacy_")}
    return result


def verify_fingerprints(root, manifest, names, expected_bytes):
    remaining = {split: entries.copy() for split, entries in names.items()}
    total_bytes = 0
    for row in records(manifest):
        split, name = row["split"], row["name"]
        if split not in remaining or name not in remaining[split]:
            raise ValueError("The byte verification manifest repeats or adds a historical image")
        path = root / "images" / split / name
        if not ready_image(path) or fingerprint(path.lstat()) != tuple(row["fingerprint"]):
            raise ValueError(f"The previously verified replica image has changed: {path}")
        remaining[split].remove(name)
        total_bytes += row["fingerprint"][2]
    if any(remaining.values()) or total_bytes != expected_bytes:
        raise ValueError("The byte verification manifest is incomplete")


def frozen_legacy_catalog(root, receipt_sha256):
    receipt = json.loads(check_file(root / "receipt.json", receipt_sha256).read_bytes())
    manifest = check_file(root / "manifest.jsonl.gz", receipt["files"]["manifest.jsonl.gz"])
    names = {split: set() for split in SPLITS}
    for row in records(manifest):
        if row["origin"] != "legacy":
            continue
        split = row["split"]
        signed = row.get("legacy_image_fingerprint")
        if split not in names or signed is None:
            return None
        sha = media_key(row["image_sha256"])
        name = f"legacy_{sha}.jpg"
        relative = PurePosixPath("images") / split / name
        if PurePosixPath(row["image"]) != relative or name in names[split]:
            raise ValueError("The sealed historical image layout is inconsistent")
        source = root / relative
        if not ready_image(source):
            raise FileNotFoundError(f"The sealed historical image is missing: {source}")
        current = fingerprint(source.lstat())
        if current != tuple(signed):
            check_file(source, sha)
            if fingerprint(source.lstat()) != current:
                raise ValueError(f"The sealed historical image changed during verification: {source}")
        names[split].add(name)
    if not any(names.values()) or replica_names(root) != names:
        return None
    return image_catalog(names)


def check_preseed_proof(root, evidence, expected_catalog):
    output = evidence / "scan"
    seal = json.loads((output / "receipt.json").read_bytes())
    catalog = json.loads(check_file(evidence / "catalog.json", seal["catalog_sha256"]).read_bytes())
    names = replica_names(root)
    if (seal["status"] != "legacy_replica_bytes_verified" or seal["root"] != str(root)
            or seal["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            or seal["splits"] != expected_catalog or catalog["splits"] != expected_catalog
            or image_catalog(names) != expected_catalog
            or seal["images"] != sum(map(len, names.values()))):
        raise ValueError("The preseed byte proof does not match the finalized historical scope")
    manifest = output / "verified-legacy-replica.jsonl.gz"
    check_file(manifest, seal["files"][manifest.name])
    verify_fingerprints(root, manifest, names, seal["bytes"])


def verify_images(root, catalog_path, output, workers):
    catalog_sha = checksum(catalog_path)
    catalog = json.loads(catalog_path.read_bytes())
    names = replica_names(root)
    if catalog["status"] != "legacy_replica_catalog" or image_catalog(names) != catalog["splits"]:
        raise ValueError("The replica's historical image names differ from the approved split")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (output / "verify.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = output / "receipt.json"
        manifest = output / "verified-legacy-replica.jsonl.gz"
        if receipt.is_file():
            seal = json.loads(receipt.read_bytes())
            if (seal["status"] != "legacy_replica_bytes_verified" or seal["root"] != str(root)
                    or seal["catalog_sha256"] != catalog_sha):
                raise ValueError("The existing verification belongs to a different replica")
            check_file(manifest, seal["files"][manifest.name])
            verify_fingerprints(root, manifest, names, seal["bytes"])
            return

        def verify(item):
            split, name = item
            sha = LEGACY_NAME.fullmatch(name)[1]
            path = root / "images" / split / name
            if not ready_image(path):
                raise FileNotFoundError(f"An approved historical image is missing: {path}")
            before = fingerprint(path.lstat())
            check_file(path, sha)
            if fingerprint(path.lstat()) != before:
                raise ValueError(f"Historical image changed during verification: {path}")
            return {"split": split, "name": name, "fingerprint": before}

        source = ((split, name) for split in SPLITS for name in sorted(names[split]))
        checked = total_bytes = 0
        planned = sum(map(len, names.values()))
        partial = output / (manifest.name + ".partial")
        progress = output / "progress.json"
        write_json(progress, {"status": "checking_legacy_bytes", "checked": 0, "images": planned,
                              "bytes": 0, "at": now(), "pid": os.getpid()})
        with ThreadPoolExecutor(max_workers=workers) as pool, gzip.open(
            partial, "wt", encoding="utf-8", compresslevel=1,
        ) as stream:
            while batch := list(islice(source, 1024)):
                for row in pool.map(verify, batch):
                    emit(stream, row)
                    checked += 1
                    total_bytes += row["fingerprint"][2]
                write_json(progress, {"status": "checking_legacy_bytes", "checked": checked, "images": planned,
                                      "bytes": total_bytes, "at": now(), "pid": os.getpid()})
        check_file(catalog_path, catalog_sha)
        partial.replace(manifest)
        write_json(receipt, {
            "status": "legacy_replica_bytes_verified", "root": str(root), "catalog_sha256": catalog_sha,
            "splits": catalog["splits"], "images": checked, "bytes": total_bytes, "at": now(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "files": {manifest.name: checksum(manifest)},
        })
        write_json(progress, {"status": "complete", "checked": checked, "images": planned, "bytes": total_bytes, "at": now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    derive = sub.add_parser("derive")
    for name in ("plan", "previous", "output"):
        derive.add_argument("--" + name, type=Path, required=True)
    verify = sub.add_parser("verify")
    for name in ("root", "catalog", "output"):
        verify.add_argument("--" + name, type=Path, required=True)
    verify.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "derive":
        write_json(args.output, derive_catalog(args.plan, args.previous))
    else:
        if args.workers <= 0:
            parser.error("--workers must be positive")
        verify_images(args.root.resolve(), args.catalog, args.output, args.workers)


if __name__ == "__main__":
    main()
