"""Bounded within-species sampling using training sources, ages and capture groups."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


def source_age_weights(items, frozen: Path) -> np.ndarray:
    """Return one weight per animal index. No counts or labels from held-out frames."""
    frames = {}
    with gzip.open(frozen / "manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                continue
            name = str(frozen / row["image"])
            if name in frames:
                raise ValueError(f"Duplicate training frame: {name}")
            frames[name] = row["origin"], row["group_id"]
    counts = Counter()
    strata = Counter()
    events = []
    for item in items:
        name = item["image"]
        if name not in frames:
            raise ValueError(f"Box index references a frame outside the training split: {name}")
        origin, group = frames[name]
        stratum = (int(item["sp_id"]), origin, int(item["a_id"]))
        event = (stratum, group)
        counts[event] += 1
        strata[stratum] += 1
        events.append(event)

    # Within a species, give each source/age stratum mass proportional to sqrt(n).
    # Divide that mass among captures in the same way, then equally among boxes.
    event_mass = defaultdict(float)
    for (stratum, _), n in counts.items():
        event_mass[stratum] += np.sqrt(n)
    mass = {(key, group): np.sqrt(strata[key] / n) / event_mass[key]
            for (key, group), n in counts.items()}
    weights = np.fromiter((mass[e] for e in events), dtype=np.float64, count=len(items))
    species = np.fromiter((int(it["sp_id"]) for it in items), dtype=np.int64, count=len(items))
    sizes = np.bincount(species)
    weights *= sizes[species] / np.bincount(species, weights)[species]
    # Mix 75% uniform with 25% stratified, cap tiny cells, redistribute the
    # clipped mass within the same species. Mean 1, min 0.75 and max 2.
    weights = np.minimum(2., .75 + .25 * weights)
    means = np.bincount(species, weights)[species] / sizes[species]
    weights += (2. - weights) * (1. - means) / (2. - means)
    return weights


def weighted_draws(indices, pools, items, weights, seed, epoch):
    """Use replacement if the cycle experiment was rejected. Preserve every slot."""
    rng = np.random.default_rng([seed, epoch, 73])
    slots = defaultdict(list)
    for j, (kind, index) in enumerate(indices):
        if kind == 0:
            slots[int(items[index]["sp_id"])].append(j)
    for sp, positions in slots.items():
        pool = pools[sp]
        p = weights[pool]
        picks = rng.choice(pool, len(positions), replace=True, p=p / p.sum())
        for pos, pick in zip(positions, picks):
            indices[pos] = (0, int(pick))
