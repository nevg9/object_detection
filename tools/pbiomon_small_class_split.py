"""Assign reviewed pictures to train and test by small class and capture group."""

from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class Group:
    images: int
    class_images: Counter


def small_classes(frame):
    return {(box["species"], box["gender"], box["age"]) for box in frame["boxes"]}


def choose_test_groups(groups, historical_class_images, historical_images, blocked=(), *, cohorts=None, cohort_budgets=None):
    """Aim for a 90/10 image split while covering testable classes and preserving groups."""
    blocked = set(blocked)
    totals = Counter(historical_class_images)
    for group in groups.values():
        totals.update(group.class_images)
    training_only = {name for name, count in totals.items() if count <= 3}
    limited_groups = {key for key, group in groups.items() if training_only.intersection(group.class_images)}
    available = sorted(set(groups) - blocked - limited_groups)
    by_class = defaultdict(list)
    for key in available:
        for name in groups[key].class_images:
            by_class[name].append(key)
    targets = {name: max(1, (totals[name] + 5) // 10) for name in by_class}
    budget = (historical_images + sum(group.images for group in groups.values())) // 10
    cohort_sizes = Counter()
    if cohort_budgets is not None and (cohorts is None or sum(cohort_budgets.values()) != budget):
        raise ValueError("Source quotas must cover the same test budget")
    order = sorted(targets, key=lambda name: (len(by_class[name]), totals[name], name))
    selected = set()
    tested = Counter()
    used = 0

    def reserve(key):
        nonlocal used
        group = groups[key]
        if key in selected or used + group.images > budget:
            return False
        if cohort_budgets is not None:
            cohort = cohorts[key]
            if cohort_sizes[cohort] + group.images > cohort_budgets[cohort]:
                return False
        if any(tested[name] + count >= totals[name] for name, count in group.class_images.items()):
            return False
        selected.add(key)
        used += group.images
        if cohort_budgets is not None:
            cohort_sizes[cohort] += group.images
        tested.update(group.class_images)
        return True

    # Choose a compact group for initial class coverage before spending the budget
    # on well-represented classes. The later passes use the stable group keys.
    for name in order:
        if not tested[name]:
            for key in sorted(by_class[name], key=lambda key: (groups[key].images, key)):
                if reserve(key):
                    break
    for name in order:
        for key in by_class[name]:
            if tested[name] >= targets[name] or used >= budget:
                break
            reserve(key)
    for key in available:
        if used >= budget:
            break
        reserve(key)

    report = {
        "capture_groups": len(groups), "reserved_capture_groups": len(selected),
        "train_exposure_blocked_groups": len(blocked), "groups_with_training_only_classes": len(limited_groups),
        "training_only_classes_up_to_three_images": len(training_only), "target_test_images": budget,
        "reserved_candidate_images": used, "test_image_shortfall": budget-used,
        "classes_with_eligible_test_groups": len(by_class), "test_classes": len(tested),
        "class_counts": [{"class": name, "total": totals[name], "test_target": targets.get(name, 0),
                          "test": tested[name], "train": totals[name]-tested[name]} for name in sorted(totals)],
    }
    if cohort_budgets is not None:
        report["test_target_by_source"] = cohort_budgets
        report["test_images_by_source"] = {name: cohort_sizes[name] for name in cohort_budgets}
    return selected, report


def identities(sha, capture, displays):
    yield "original", sha
    if sha in capture:
        yield "capture_link", capture[sha]
    if sha in displays:
        yield "displayed_photo", displays[sha]


def partition(entries, frames, capture, displays, previous_train, historical_class_images,
              historical_images, overlaps, near):
    # Join originals, confirmed capture links and identical photos, including links
    # that span more than two resources. Different captures can share a station.
    owners = {}
    parents = {}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for key, row in sorted(entries.items()):
        if not frames[key]:
            continue
        parents[key] = key
        for identity in identities(row["media_sha256"], capture, displays):
            previous = owners.setdefault(identity, key)
            if previous != key:
                parents[root(key)] = root(previous)

    exposed = set()
    for sha in previous_train:
        exposed.update(identities(sha, capture, displays))
    for row in overlaps.values():
        if "train" not in row["exact_legacy_splits"] and "train" not in row["same_name_legacy_splits"]:
            continue
        exposed.update(identities(row["media_sha256"], capture, displays))
    blocked = {root(key) for identity, key in owners.items() if identity in exposed}
    blocked.update(root(key) for key, _ in near if key in parents)

    groups = {}
    for key in parents:
        group = groups.setdefault(root(key), Group(0, Counter()))
        for frame in frames[key].values():
            group.images += 1
            group.class_images.update(small_classes(frame))
    selected, report = choose_test_groups(groups, historical_class_images, historical_images, blocked)
    names = {key: root(key) for key in parents}
    return names, selected, report
