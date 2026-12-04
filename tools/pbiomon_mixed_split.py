#!/usr/bin/env python3
"""Resplit approved archive and historical training inputs without changing their labels."""

import argparse
from collections import Counter, defaultdict
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import tempfile

from pbiomon_classes import class_key, extend, load_registry
from pbiomon_freeze_dataset import capture_link_groups, photo_identity_groups
from pbiomon_legacy_partitions import emit, photo_keys, records
from pbiomon_small_class_split import Group, choose_test_groups, small_classes
from pbiomon_train import check_file, checksum, write_json


class ConnectedGroups:
    def __init__(self):
        self.parents = {}
        self.owners = {}

    def root(self, node):
        while self.parents[node] != node:
            self.parents[node] = self.parents[self.parents[node]]
            node = self.parents[node]
        return node

    def add(self, node, identities):
        self.parents.setdefault(node, node)
        for identity in identities:
            a, b = sorted((self.root(node), self.root(self.owners.setdefault(identity, node))))
            self.parents[b] = a


def identities(sha, stem, event, links):
    yield "content", sha
    if stem:
        yield "filename", stem
    if event:
        yield "camera_day", tuple(event)
    if sha in links:
        yield "reviewed_capture", links[sha]


def collect_inputs(args, old, previous, approved_classes, archive_names, links):
    graph = ConnectedGroups()
    counts = defaultdict(Counter)
    labels = defaultdict(Counter)
    locked = set()
    legacy = {}
    with tempfile.TemporaryDirectory() as temporary:
        expanded = Path(temporary) / "classes.json"
        extend(check_file(args.previous / "classes.json", previous["files"]["classes.json"]), approved_classes, expanded)
        keys = [class_key(row) for row in load_registry(expanded)[0]]
    for row in records(check_file(args.previous / "manifest.jsonl.gz", previous["files"]["manifest.jsonl.gz"])):
        if row["origin"] != "legacy":
            continue
        sha = row["original_sha256"]
        group_id = row["group_id"]
        node = "legacy", group_id
        if sha in legacy:
            raise ValueError("Previous frozen legacy sample repeats an original")
        legacy[sha] = node
        stem = Path(row["source_media"]).stem.casefold()
        event = json.loads(group_id) if group_id.startswith("[") else None
        graph.add(node, identities(sha, stem, event, links))
        counts[node]["legacy"] += 1
        labels[node].update(keys[code] for code in set(row["class_ids"]))
        if row["split"] != "train":
            locked.add(node)
    legacy_names_and_days = {identity for identity in graph.owners if identity[0] in ("filename", "camera_day")}
    source = args.collected / "accepted-archive.jsonl"
    recovered_counts = Counter()
    seen = set()
    for row in records(source, compressed=False):
        identity = row["type"], row["resource_id"]
        if identity in seen:
            raise ValueError("Approved archive input repeats a resource")
        seen.add(identity)
        sha, stem = archive_names[identity]
        if sha != row["media_sha256"]:
            raise ValueError("Archive filename record has a different source digest")
        event = photo_keys({"image": stem + ".jpg"})[1] if stem else None
        node = "archive", row["group_id"]
        # Names and camera-day are additional cross-library checks. They must
        # not replace verified distinct capture groups within the archive.
        graph.add(node, (i for i in identities(sha, stem, event, links)
                         if i[0] not in ("filename", "camera_day") or i in legacy_names_and_days))
        count = len(row["frames"])
        counts[node]["archive"] += count
        recovered_counts[f"{row['split']}:{row['type']}"] += count
        for frame in row["frames"]:
            labels[node].update(small_classes(frame))
        if row["split"] == "train":
            locked.add(node)
    if recovered_counts != old["counts"] or seen != archive_names.keys():
        raise ValueError("Input approval counts or filename manifest differ from the sealed selection")
    return graph, counts, labels, locked, legacy


def partition(args, output):
    old_receipt = args.collected / "receipt.json"
    prior_receipt = args.previous / "receipt.json"
    old = json.loads(old_receipt.read_bytes())
    previous = json.loads(prior_receipt.read_bytes())
    if old["status"] != "full_archive_reviews_collected" or previous["status"] != "frozen":
        raise ValueError("Expected collected archive and frozen historical input")
    for name, digest in old["files"].items():
        check_file(args.collected / name, digest)
    names = {}
    for row in records(args.archive_filenames):
        key = row["type"], row["resource_id"]
        if key in names:
            raise ValueError("Duplicate archive identity in filename index")
        names[key] = row["media_sha256"], row["filename_stem"]
    members, displays = ({}, {}) if not args.photo_identity else photo_identity_groups(
        args.photo_identity / "receipt.json", args.photo_identity / "photo-display-identity-groups.jsonl.gz",
    )
    _, links = capture_link_groups(args.capture_links, photo_members=members, display_groups=displays)
    graph, counts, labels, locked, legacy = collect_inputs(args, old, previous,
                                                         args.collected / "approved-classes.json", names, links)
    merged_counts = defaultdict(Counter)
    merged_classes = defaultdict(Counter)
    for node in counts:
        root = graph.root(node)
        merged_counts[root].update(counts[node])
        merged_classes[root].update(labels[node])
    blocked = {graph.root(node) for node in locked}
    linked_sources = {key for key, counter in merged_counts.items() if len(counter) > 1}
    blocked.update(linked_sources)
    cohorts = {key: next(iter(counter)) for key, counter in merged_counts.items() if key not in linked_sources}
    groups = {key: Group(sum(counter.values()), merged_classes[key]) for key, counter in merged_counts.items()}
    budget = sum(group.images for group in groups.values()) // 10
    budgets = {"legacy": len(legacy) // 10, "archive": budget - len(legacy) // 10}
    selected, report = choose_test_groups(groups, {}, 0, blocked, cohorts=cohorts, cohort_budgets=budgets)
    if not all(report["test_images_by_source"].values()):
        raise ValueError("The mixed test partition needs both archive and historical training images")

    collected = output / "collected"
    collected.mkdir()
    changed, unchanged = Counter(), Counter()
    source = args.collected / "accepted-archive.jsonl"
    approvals = collected / source.name
    supplemental = output / "supplemental-training.jsonl"
    archive_counts = Counter()
    with approvals.open("x", encoding="utf-8") as out, supplemental.open("x", encoding="utf-8") as extra:
        for row in records(source, compressed=False):
            before = row["split"]
            root = graph.root(("archive", row["group_id"]))
            split = "test" if root in selected else "train"
            if before == "train" and split != "train":
                raise ValueError("Cannot move existing prepared training archive frames into test")
            row["group_id"] = json.dumps(root, ensure_ascii=False)
            row["split"] = split
            count = len(row["frames"])
            archive_counts[f"{split}:{row['type']}"] += count
            emit(out, row)
            if before != split:
                changed[row["type"]] += count
                emit(extra, row)
            elif split == "train":
                unchanged[row["type"]] += count
    holdout = output / "legacy-holdout.jsonl"
    with holdout.open("x", encoding="utf-8") as out:
        for sha, node in legacy.items():
            root = graph.root(node)
            if root in selected:
                emit(out, {"sha256": sha, "legacy_group_id": node[1], "capture_group": json.dumps(root, ensure_ascii=False),
                           "exposure_evidence": "Retrospectively held out from historical training inputs"})
    legacy_test = report["test_images_by_source"]["legacy"]
    assert sum(r["test"] for r in report["class_counts"] if r["total"] <= 3) == 0
    for name in ("approved-classes.json", "review-dispositions.jsonl.gz"):
        shutil.copyfile(args.collected / name, collected / name)
    files = {name: checksum(collected / name) for name in old["files"]}
    result = {**old, "status": "full_archive_reviews_collected",
              "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
              "split_policy": "mixed_legacy_archive_train_test", "counts": dict(archive_counts),
              "partition": report, "files": files,
              "prior_archive_collection_sha256": checksum(old_receipt),
              "legacy_holdout_sha256": checksum(holdout), "legacy_test_images": legacy_test,
              "legacy_test_historical_training_exposure": True}
    write_json(collected / "receipt.json", result)
    write_json(output / "receipt.json", {
        "status": "mixed_train_test_partitioned", "at": result["at"],
        "counts": {"archive": dict(archive_counts), "legacy": {"train": len(legacy) - legacy_test, "test": legacy_test}},
        "prepared_archive_train_reusable": dict(unchanged), "archive_test_moved_to_train": dict(changed),
        "cross_source_groups_assigned_to_train": len(linked_sources),
        "test_targets": budgets, "test_shortfall": report["test_image_shortfall"],
        "archive_filenames_sha256": checksum(args.archive_filenames), "previous_dataset_sha256": checksum(prior_receipt),
        "files": {"collected/receipt.json": checksum(collected / "receipt.json"), holdout.name: checksum(holdout),
                  supplemental.name: checksum(supplemental)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("collected", "previous", "archive-filenames", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("capture-links", "photo-identity"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with tempfile.TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as directory:
        output = Path(directory)
        partition(args, output)
        output.rename(args.out)
    print((args.out / "receipt.json").read_text(), end="")


if __name__ == "__main__":
    main()
