"""Source-aware split for canonical Pbiomon labels, after merging connected captures."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math

from pbiomon_small_class_split import DEFAULT_MAX_TEST_RATIO

UNITS = ("images", "boxes", "groups")
ALL = "all"


@dataclass
class Capture:
    origins: Counter = field(default_factory=Counter)
    images: Counter = field(default_factory=Counter)
    boxes: Counter = field(default_factory=Counter)

    def add_frame(self, origin, labels):
        """Count each canonical box, but only one hit per slice per frame."""
        self.origins[origin] += 1
        present = set()
        for species, gender, age in labels:
            keys = (
                (ALL, "exact", species, gender, age),
                (origin, "exact", species, gender, age),
                (origin, "species", species),
                (origin, "gender", species, gender),
                (origin, "age", species, age),
            )
            self.boxes.update(keys)
            present.update(keys)
        self.images.update(present)

    def merge(self, other):
        self.origins.update(other.origins)
        self.images.update(other.images)
        self.boxes.update(other.boxes)

    def counts(self):
        for key, n in self.images.items():
            yield key, (n, self.boxes[key], 1)


def _summarize(groups, keys):
    origins = Counter()
    totals = defaultdict(lambda: [0, 0, 0])
    for name in keys:
        group = groups[name]
        origins.update(group.origins)
        for key, (images, boxes, _) in group.counts():
            row = totals[key]
            row[0] += images
            row[1] += boxes
            row[2] += 1
    return origins, totals


def _order(key):
    # The registry permits null attributes for classes without age or gender.
    return json.dumps(key, ensure_ascii=False, separators=(",", ":"))


def split_counts(groups, selected):
    _, totals = _summarize(groups, groups)
    _, tests = _summarize(groups, selected)
    rows = []
    for key in sorted(totals, key=_order):
        row = {"origin": key[0], "axis": key[1], "class": list(key[2:])}
        for unit, total, test in zip(UNITS, totals[key], tests[key]):
            row[unit] = {"train": total - test, "test": test}
        rows.append(row)
    return rows


def _budgets(origins):
    """Use actual source counts, including both parts of a linked photo/video group."""
    budgets = {o: n // 10 for o, n in origins.items()}
    remainder = sum(origins.values()) // 10 - sum(budgets.values())
    for origin in sorted(origins, key=lambda o: (-(origins[o] % 10), o))[:remainder]:
        budgets[origin] += 1
    return budgets


def choose_source_groups(groups, blocked=(), *, max_test_ratio=DEFAULT_MAX_TEST_RATIO):
    """Keep entire captures together. Hard limits take precedence over the 10% targets."""
    if (isinstance(max_test_ratio, bool) or not isinstance(max_test_ratio, (float, int))
            or not math.isfinite(max_test_ratio) or not 0 < max_test_ratio <= 1):
        raise ValueError("max_test_ratio must be in (0, 1]")
    blocked = set(blocked)
    origins, totals = _summarize(groups, groups)
    budget = _budgets(origins)
    train_only = {k for k, ns in totals.items() if k[0] == ALL and ns[0] <= 3}

    def cap(n):
        # A singleton stays in train. For small strata a single test unit can
        # exceed 20%, but never the size of its training counterpart.
        return min(n // 2, max(1, int(n * max_test_ratio + 1e-12)))

    limits = {k: tuple(map(cap, ns)) for k, ns in totals.items()}
    selected = set()
    used = Counter()
    tested = defaultdict(lambda: [0, 0, 0])

    def fits(name):
        group = groups[name]
        if any(used[o] + n > budget[o] for o, n in group.origins.items()):
            return False
        for k, ns in group.counts():
            if any(a + b > limit for a, b, limit in zip(tested[k], ns, limits[k])):
                return False
        return True

    def reserve(name):
        if name in selected or not fits(name):
            return False
        selected.add(name)
        used.update(groups[name].origins)
        for k, (images, boxes, _) in groups[name].counts():
            tested[k][0] += images
            tested[k][1] += boxes
            tested[k][2] += 1
        return True

    # Stable pseudo-random priority avoids systematically taking short clips or
    # entire runs of adjacent camera IDs. It never depends on model predictions.
    def priority(name):
        return hashlib.sha256(_order(name).encode()).digest()

    limited = {name for name, group in groups.items() if not train_only.isdisjoint(group.images)}
    candidates = set(groups) - blocked - limited
    eligible = sorted((name for name in candidates if fits(name)), key=priority)
    by_class = defaultdict(list)
    for name in eligible:
        for k in groups[name].images:
            if k[1] == "exact":
                by_class[k].append(name)
    order = sorted(by_class, key=lambda k: (len(by_class[k]), totals[k][0], _order(k)))
    # Cover rare complete classes first, then their available sources.
    for k in sorted(order, key=lambda k: k[0] != ALL):
        if not tested[k][0]:
            for name in by_class[k]:
                if reserve(name):
                    break

    # Approach 10% for each source and complete class. Use frame and box
    # counts together, with no bias toward either one-frame or multi-animal clips.
    for k in order:
        if k[0] == ALL:
            continue
        frames, boxes, _ = totals[k]
        for name in by_class[k]:
            f, b, _ = tested[k]
            if 10 * f >= frames and 10 * b >= boxes:
                break
            if name in selected:
                continue
            group = groups[name]
            delta_f = abs(10 * (f + group.images[k]) - frames) - abs(10 * f - frames)
            delta_b = abs(10 * (b + group.boxes[k]) - boxes) - abs(10 * b - boxes)
            if delta_f * boxes + delta_b * frames < 0:
                reserve(name)

    for name in eligible:
        if used == budget:
            break
        reserve(name)

    rows = split_counts(groups, selected)
    inversions = {unit: sum(row[unit]["test"] > row[unit]["train"] for row in rows) for unit in UNITS}
    if any(inversions.values()) or selected & blocked:
        raise ValueError("Unsafe source split")
    classes = []
    for k in sorted((k for k in totals if k[0] == ALL), key=_order):
        total, test = totals[k][0], tested[k][0]
        classes.append({"class": k[2:], "total": total, "test": test, "train": total - test,
                        "test_target": max(1, (total + 5) // 10) if k in by_class else 0})
    report = {
        "method": "source_capture_v1",
        "capture_groups": len(groups), "reserved_capture_groups": len(selected),
        "train_exposure_blocked_groups": len(blocked), "groups_with_training_only_classes": len(limited),
        "oversized_groups_kept_in_train": len(candidates) - len(eligible),
        "training_only_classes_up_to_three_images": len(train_only),
        "target_test_images": sum(budget.values()), "reserved_candidate_images": sum(used.values()),
        "test_image_shortfall": sum(budget.values()) - sum(used.values()),
        "test_target_by_source": budget, "test_images_by_source": {o: used[o] for o in budget},
        "classes_with_eligible_test_groups": sum(k[0] == ALL for k in by_class),
        "test_classes": sum(row["test"] > 0 for row in classes),
        "max_test_ratio": max_test_ratio,
        "max_observed_test_ratio": round(max((r["test"] / r["total"] for r in classes), default=0), 6),
        "inverted_classes_test_gt_train": sum(r["test"] > r["train"] for r in classes),
        "inverted_slices_test_gt_train": inversions,
        "class_counts": classes,
    }
    return selected, report, rows
