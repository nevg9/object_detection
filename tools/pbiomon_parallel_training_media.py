#!/usr/bin/env python3
"""Complete a running archive preparation by building its approved tail in parallel."""

import argparse
import datetime as dt
import gzip
from itertools import chain, islice, zip_longest
import json
import os
from pathlib import Path, PurePosixPath
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zlib

from pbiomon_legacy_partitions import emit, records
from pbiomon_train import check_file, checksum, compact_training_video_settings, write_json


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def verified_receipt(root, input_sha, samples):
    receipt = load(root / "receipt.json")
    if receipt is None:
        return False
    if (receipt["status"] != "archive_training_media_staged"
            or receipt["archive_reviews_sha256"] != input_sha
            or receipt["sample_count"] != samples
            or receipt["settings"] != compact_training_video_settings()):
        raise ValueError(f"Prepared receipt differs from the approved input: {root}")
    index = root / "training-media.jsonl.gz"
    check_file(index, receipt["files"][index.name])
    return True


def split_reviews(args, before, after):
    count = 0
    cutoff = args.samples - args.tail_samples
    with before.open("w", encoding="utf-8") as prefix, after.open("w", encoding="utf-8") as tail:
        prefix_count = 0
        for row in records(args.accepted, compressed=args.accepted.suffix == ".gz"):
            if row["split"] != "train":
                continue
            size = len(row["frames"])
            if not size:
                raise ValueError("Cannot partition an empty training approval")
            count += size
            if prefix_count < cutoff:
                emit(prefix, row)
                prefix_count += size
            else:
                emit(tail, row)
    if count != args.samples or not 0 < prefix_count < count:
        raise ValueError("The partition does not cover the approved training count")
    check_file(args.accepted, args.sha256)
    return prefix_count, count - prefix_count


def existing_tail_plan(args):
    work = args.existing_tail_work
    if work.resolve() == args.work.resolve():
        raise ValueError("Use a separate work directory for the additional part")
    plan = load(work / "parallel-status.json")
    if (not plan or plan["accepted_sha256"] != args.sha256 or plan["tail_samples"] <= 0
            or plan["prefix_samples"] + plan["tail_samples"] != args.samples
            or not 0 < args.tail_samples < plan["prefix_samples"]):
        raise ValueError("The running tail does not match the complete approved training scope")
    tail = args.out.parent / f".{args.out.name}-parallel-tail"
    if Path(plan["tail_output"]) != tail:
        raise ValueError("The running tail output is outside the original staging layout")
    prefix_rows = check_file(work / "prefix-approvals.jsonl", plan["prefix_approvals_sha256"])
    tail_rows = check_file(work / "tail-approvals.jsonl", plan["tail_approvals_sha256"])
    original = (row for row in records(args.accepted, compressed=args.accepted.suffix == ".gz")
                if row["split"] == "train")
    previous = chain(records(prefix_rows, compressed=False), records(tail_rows, compressed=False))
    if any(a != b for a, b in zip_longest(original, previous)):
        raise ValueError("The running partition does not reproduce the approved resource sequence")
    prefix_args = argparse.Namespace(accepted=prefix_rows, samples=plan["prefix_samples"],
                                     tail_samples=args.tail_samples, sha256=plan["prefix_approvals_sha256"])
    return prefix_args, tail, plan


def identity(row, frame):
    return (row["type"], str(row["resource_id"]), row["media_sha256"], row["bundle_sha256"], frame)


def complete_gzip_rows(path):
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    remaining = b""
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            lines = (remaining + decoder.decompress(block)).split(b"\n")
            remaining = lines.pop()
            for line in lines:
                yield json.loads(line)


def seal_prefix(live_index, approvals, output, samples, approved_sha):
    if verified_receipt(output, approved_sha, samples):
        return True
    expected = {identity(row, frame["frame_id"])
                for row in records(approvals, compressed=False) for frame in row["frames"]}
    if len(expected) != samples:
        raise ValueError("The prefix approvals contain repeated frames")
    live_root = live_index.parent.resolve()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary)
        index = stage / "training-media.jsonl.gz"
        with gzip.open(index, "wt", encoding="utf-8", compresslevel=1) as stream:
            for row in islice(complete_gzip_rows(live_index), samples):
                key = identity(row, row["frame_id"])
                if key not in expected:
                    raise ValueError("The live output prefix differs from its approved frame order or scope")
                expected.remove(key)
                relative = PurePosixPath(row["webp_path"])
                if (relative.is_absolute() or not relative.parts or relative.parts[0] != "media"
                        or ".." in relative.parts or relative.suffix != ".webp"):
                    raise ValueError("The live output index has an unexpected media path")
                source = live_root / relative
                if live_root not in source.resolve().parents:
                    raise ValueError("The live output index points outside its staging directory")
                info = source.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or info.st_mode & 0o222:
                    raise ValueError("The live output is missing a finished, read-only media file")
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, target, follow_symlinks=False)
                emit(stream, row)
        if expected:
            return False
        write_json(stage / "receipt.json", {
            "status": "archive_training_media_staged",
            "archive_reviews_sha256": approved_sha,
            "sample_count": samples,
            "settings": compact_training_video_settings(),
            "files": {index.name: checksum(index)},
        })
        stage.rename(output)
    return True


def process_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except FileNotFoundError:
        return None


def adopt(args, candidate, original, start, state):
    if verified_receipt(args.out, args.sha256, args.samples):
        return "original_complete"
    if args.out.exists() or not verified_receipt(candidate, args.sha256, args.samples):
        raise ValueError("Cannot publish the combined training archive")
    try:
        candidate.rename(args.out)
    except OSError:
        if verified_receipt(args.out, args.sha256, args.samples):
            return "original_complete"
        raise

    pid = original["pid"]
    if process_start(pid) == start:
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 15
        while process_start(pid) == start and time.monotonic() < deadline:
            time.sleep(.25)
    if process_start(pid) != start:
        write_json(state, {"status": "complete", "command_sha256": original["command_sha256"], "at": now(),
                           "receipt": str(args.out / "receipt.json"), "completion": "verified_parallel_parts"})
    return "parallel_parts_complete"


def media_command(args, accepted, target):
    tool = Path(__file__).with_name("pbiomon_stage_training_media.py")
    return [sys.executable, "-u", str(tool), "--archive", str(args.archive), "--accepted", str(accepted),
            "--out", str(target), "--workers", str(args.workers), "--prefetch", str(args.prefetch)]


def build_tail(args, reviews, target, approved_sha, samples):
    if verified_receipt(target, approved_sha, samples):
        return True
    repair = [component for flag, paths in (("--prefix", args.prefix), ("--segment", args.segment))
              for path in paths for component in (flag, str(path))]
    command = media_command(args, reviews, target) + repair
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True) as worker:
        while worker.poll() is None:
            if verified_receipt(args.out, args.sha256, args.samples):
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                return False
            time.sleep(30)
        if worker.returncode != 0 or not verified_receipt(target, approved_sha, samples):
            raise RuntimeError("Parallel tail preparation did not produce its approved receipt")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "accepted", "out", "live-index", "original-stage", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--tail-samples", type=int, required=True,
                        help="Target size of the new part, taken from the end of the remaining prefix")
    parser.add_argument("--existing-tail-work", type=Path,
                        help="Reuse the first parallel tail's plan and sealed output")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch", type=int, default=32)
    parser.add_argument("--prefix", type=Path, action="append", default=[])
    parser.add_argument("--segment", type=Path, action="append", default=[])
    args = parser.parse_args()
    os.umask(0o077)
    if not 0 < args.tail_samples < args.samples:
        parser.error("The tail must contain only part of the approved training data")
    if args.live_index.parent.parent != args.out.parent or not args.live_index.parent.name.startswith(f".{args.out.name}-"):
        parser.error("Use the running stage's temporary index beside the intended output")
    check_file(args.accepted, args.sha256)
    if verified_receipt(args.out, args.sha256, args.samples):
        return
    state = args.original_stage / "state.json"
    original = load(state)
    if original is None or original["status"] != "running":
        raise ValueError("The original preparation stage is not running")
    pid = original["pid"]
    start = process_start(pid)
    arguments = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if start is None or os.getpgid(pid) != pid or os.fsencode(args.original_stage) not in arguments:
        raise ValueError("Original preparation worker does not match the requested stage")

    args.work.mkdir(parents=True, exist_ok=True)
    prefix, tail = args.work / "prefix-approvals.jsonl", args.work / "tail-approvals.jsonl"
    additional = existing_tail_plan(args) if args.existing_tail_work else None
    prefix_count, tail_count = split_reviews(additional[0] if additional else args, prefix, tail)
    prefix_sha, tail_sha = checksum(prefix), checksum(tail)
    progress = args.work / "parallel-status.json"
    details = {"accepted_sha256": args.sha256, "prefix_samples": prefix_count, "tail_samples": tail_count,
               "prefix_approvals_sha256": prefix_sha, "tail_approvals_sha256": tail_sha,
               "original_stage_pid": pid, "original_start_tick": start}
    prepared_tail = args.out.parent / f".{args.out.name}-parallel-tail"
    prepared_prefix = args.out.parent / f".{args.out.name}-parallel-prefix"
    combined = args.out.parent / f".{args.out.name}-parallel-combined"
    if additional:
        _, prior_tail, prior_plan = additional
        prepared_tail = args.out.parent / f".{args.out.name}-parallel-middle"
        prepared_prefix = args.out.parent / f".{args.out.name}-parallel-refined-prefix"
        combined = args.out.parent / f".{args.out.name}-parallel-refined-combined"
        details.update({"middle_samples": tail_count, "middle_approvals_sha256": tail_sha,
                        "tail_samples": prior_plan["tail_samples"], "tail_approvals_sha256": prior_plan["tail_approvals_sha256"],
                        "tail_output": str(prior_tail), "middle_output": str(prepared_tail)})
    else:
        details["tail_output"] = str(prepared_tail)
    write_json(progress, {"status": "building_middle" if additional else "building_tail", **details, "at": now()})
    if not build_tail(args, tail, prepared_tail, tail_sha, tail_count):
        write_json(progress, {"status": "original_complete", **details, "at": now()})
        return
    sources = [prepared_prefix, prepared_tail]
    if additional:
        write_json(progress, {"status": "waiting_for_verified_tail", **details, "at": now()})
        while not verified_receipt(prior_tail, prior_plan["tail_approvals_sha256"], prior_plan["tail_samples"]):
            if verified_receipt(args.out, args.sha256, args.samples):
                write_json(progress, {"status": "original_complete", **details, "at": now()})
                return
            previous_state = load(args.existing_tail_work.parent / "state.json") or {}
            if previous_state.get("status") == "failed":
                raise RuntimeError("The previously scheduled tail did not produce a verified receipt")
            time.sleep(30)
        sources.append(prior_tail)
    write_json(progress, {"status": "waiting_for_original_prefix", **details, "at": now()})
    while not verified_receipt(args.out, args.sha256, args.samples):
        if process_start(pid) != start:
            if verified_receipt(args.out, args.sha256, args.samples):
                break
            raise RuntimeError("Original preparation ended before publishing the required prefix")
        counters = load(args.live_index.parent / "progress.json") or {}
        if counters.get("samples_written", 0) >= prefix_count:
            try:
                if seal_prefix(args.live_index, prefix, prepared_prefix, prefix_count, prefix_sha):
                    break
            except FileNotFoundError:
                if not verified_receipt(args.out, args.sha256, args.samples):
                    raise
                break
        time.sleep(30)
    if verified_receipt(args.out, args.sha256, args.samples):
        write_json(progress, {"status": "original_complete", **details, "at": now()})
        return

    write_json(progress, {"status": "merging_verified_parts", **details, "at": now()})
    if not verified_receipt(combined, args.sha256, args.samples):
        options = [arg for source in sources for arg in ("--reuse-prepared", str(source))]
        subprocess.run(media_command(args, args.accepted, combined) + options + ["--reuse-only"], check=True)
    result = adopt(args, combined, original, start, state)
    write_json(progress, {"status": result, **details, "at": now(), "receipt": str(args.out / "receipt.json")})


if __name__ == "__main__":
    main()
