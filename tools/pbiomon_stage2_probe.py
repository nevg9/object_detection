#!/usr/bin/env python3
"""Train an exact-label linear classifier on frozen Stage-2 features, using train crops only."""

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pbiomon_attr_head import build_attribute_schema
from pbiomon_crop_utils import (
    IMAGENET_MEAN, IMAGENET_STD, extract_square_crop, is_night_ir_bgr, read_jsonl_gz, write_jsonl_gz,
)
from pbiomon_train import checksum, write_json


def train_groups(frozen):
    allowed = {str(frozen / s.strip()) for s in (frozen / "train.txt").read_text().splitlines() if s.strip()}
    groups = {}
    excluded = set()
    with gzip.open(frozen / "manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path = str(frozen / row["image"])
            group = row["group_id"]
            if row["split"] != "train":
                if path in allowed:
                    raise ValueError("Held-out frame in training list")
                excluded.add(group)
                continue
            if path in groups or not group:
                raise ValueError("Ambiguous training capture")
            groups[path] = group
    if allowed != groups.keys() or excluded.intersection(groups.values()):
        raise ValueError("Training list or capture split inconsistent with manifest")
    return groups


def select_boxes(frozen, index, registry, cap, seed):
    """Sample without replacement, taking one box per capture before repeating a capture."""
    if cap < 1:
        raise ValueError("Expected a positive class cap")
    schema = build_attribute_schema(registry)
    ids = {key: i for i, key in enumerate(zip(schema["cls_to_sp"], schema["cls_to_g"], schema["cls_to_a"]))}
    captures = train_groups(frozen)
    by_class = defaultdict(lambda: defaultdict(list))
    missing = 0
    with gzip.open(index, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            path = row["image"]
            if path not in captures or row["is_bg"]:
                raise ValueError("Expected a verified training animal")
            cid = ids[row["sp_id"], row["g_id"], row["a_id"]]
            if not (registry[cid].get("gender") and registry[cid].get("age")):
                missing += 1
                continue
            by_class[cid][captures[path]].append(
                dict(image=path, norm_xywh=row["norm_xywh"], label=cid)
            )
    rng = np.random.default_rng(seed)
    selected = []
    for cid in sorted(by_class):
        pools = list(by_class[cid].values())
        for pool in pools:
            rng.shuffle(pool)
        remaining = cap
        while pools and remaining:
            rng.shuffle(pools)
            picked = [pool.pop() for pool in pools[:remaining]]
            selected.extend(picked)
            remaining -= len(picked)
            pools = [pool for pool in pools if pool]
    rng.shuffle(selected)
    return selected, missing


def prepare(args):
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    rows, missing = select_boxes(args.frozen, args.index, registry, args.cap, args.seed)
    if not rows:
        raise ValueError("No eligible training boxes")
    plan = args.work / "sample.jsonl.gz"
    write_jsonl_gz(plan, rows)
    info = dict(split="train", selected=len(rows), missing=missing, classes=len({x["label"] for x in rows}),
                seed=args.seed, cap=args.cap, plan_sha256=checksum(plan), index_sha256=checksum(args.index),
                registry_sha256=checksum(args.frozen / "classes.json"),
                train_sha256=checksum(args.frozen / "train.txt"))
    write_json(args.work / "sample.json", info)
    print(json.dumps(info), flush=True)


class TrainCrops(Dataset):
    def __init__(self, rows, size, margin):
        self.rows, self.size, self.margin = rows, size, margin

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = cv2.imread(row["image"])
        if img is None:
            # Exclude unreadable images explicitly, never label a blank crop as wildlife.
            return torch.zeros((3, self.size, self.size)), False
        h, w = img.shape[:2]
        x, y, bw, bh = row["norm_xywh"]
        box = ((x - bw/2)*w, (y - bh/2)*h, (x + bw/2)*w, (y + bh/2)*h)
        rgb, _ = extract_square_crop(img, box, context_margin=self.margin, jitter=0.,
                                     out_size=self.size, is_ir=is_night_ir_bgr(img))
        x = (rgb.astype(np.float32) / 255. - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x.transpose(2, 0, 1)), True


def checked_plan(work, frozen):
    info = json.loads((work / "sample.json").read_bytes())
    plan = work / "sample.jsonl.gz"
    if (info["split"] != "train" or checksum(plan) != info["plan_sha256"]
            or checksum(frozen / "classes.json") != info["registry_sha256"]
            or checksum(frozen / "train.txt") != info["train_sha256"]):
        raise ValueError("Changed feature-training inputs")
    return info, read_jsonl_gz(plan)


@torch.inference_mode()
def extract(args):
    from pbiomon_cascade_v2_joint_eval import load_joint_model
    cv2.setNumThreads(0)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    info, rows = checked_plan(args.work, args.frozen)
    rows = rows[rank::world]
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    model, cfg, _ = load_joint_model(args.checkpoint, registry, args.cache_dir, device)
    loader = DataLoader(TrainCrops(rows, cfg["imgsz"], cfg["context_margin"]), batch_size=128,
                        num_workers=args.workers, shuffle=False, pin_memory=device.type == "cuda")
    features, valid = [], []
    for i, (batch, ok) in enumerate(loader):
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            vis = model.backbone(batch.to(device, non_blocking=True))
        features.append(vis.half().cpu().numpy())
        valid.append(ok.numpy())
        if rank == 0 and (i % 25 == 0 or i + 1 == len(loader)):
            print(f"[train features] batch {i+1}/{len(loader)}", flush=True)
    with (args.work / f"train-{rank}.npz").open("xb") as f:
        np.savez(f, features=np.concatenate(features), valid=np.concatenate(valid),
                 rank=rank, world=world, plan_sha256=info["plan_sha256"],
                 checkpoint_sha256=checksum(args.checkpoint))


def load_training(work, frozen, checkpoint):
    info, rows = checked_plan(work, frozen)
    with np.load(work / "train-0.npz", allow_pickle=False) as first:
        world = int(first["world"])
    data, labels = [], []
    for rank in range(world):
        y = np.asarray([r["label"] for r in rows[rank::world]], dtype=np.int64)
        with np.load(work / f"train-{rank}.npz", allow_pickle=False) as shard:
            if (int(shard["rank"]) != rank or int(shard["world"]) != world
                    or str(shard["plan_sha256"]) != info["plan_sha256"]
                    or str(shard["checkpoint_sha256"]) != checkpoint):
                raise ValueError("Incompatible training features")
            x, mask = shard["features"], shard["valid"]
            if mask.dtype != bool or mask.shape != y.shape or len(x) != len(y) or not np.isfinite(x).all():
                raise ValueError("Invalid training features")
            data.append(x[mask])
            labels.append(y[mask])
    return info, torch.from_numpy(np.concatenate(data)), torch.from_numpy(np.concatenate(labels))


def normalized_features(x, center, scale):
    return nn.functional.normalize((x.float() - center) / scale, dim=1) * x.shape[1] ** .5


def _within_species(logits, species, n_species):
    peaks = np.full(n_species, -np.inf)
    np.maximum.at(peaks, species, logits)
    centered = logits - peaks[species]
    norm = np.bincount(species, weights=np.exp(centered), minlength=n_species)
    return centered - np.log(norm[species])


def adjust_head_prior(logits, predictions, sampled, cap, boxes, species, species_prior, power, species_weight, *,
                      support=0., cls_ga=None):
    """Correct the head's capped and weighted class frequency, then optionally pool species odds."""
    if not (0 <= power <= 1 and 0 <= species_weight <= 1):
        raise ValueError("Head prior power and species weight must be in [0, 1]")
    if cap < 1 or not (sampled > 0).any() or (boxes < sampled).any():
        raise ValueError("Invalid sampled or original training frequencies")
    if support < 0 or not np.isfinite(support) or (support and cls_ga is None):
        raise ValueError("Support shrinkage requires a nonnegative strength and class attributes")
    supported = sampled > 0
    pool_species = species_weight > 0
    if support:
        sp_count = np.bincount(species, weights=sampled, minlength=len(species_prior))
        species_weight = species_weight * np.sqrt(sp_count / (sp_count + support))
        trust = np.sqrt(sampled / (sampled + support))
    n = np.maximum(sampled, 1)
    effective = n * np.minimum(5., np.sqrt(cap / n))
    offset = (power * np.log(np.maximum(boxes, 1) / effective)).astype(np.float32)
    offset[sampled == 0] = 0.
    adjusted, scores = {}, {}
    for k, (bg, person, raw, gender, age) in predictions.items():
        head = logits[k] + offset
        if pool_species:
            # Convert back to pre-prior scores because the existing evaluator applies
            # the species training prior exactly once, after the two heads are pooled.
            mass = np.zeros(len(head), dtype=np.float64)
            mass[supported] = np.exp((head[supported] - head[supported].max()).astype(np.float64))
            aux = np.bincount(species, weights=mass, minlength=len(species_prior))
            aux /= aux.sum()
            base = np.maximum(raw, 1e-7) * species_prior
            base /= base.sum()
            ratio = np.where(aux > 0, np.maximum(aux, 1e-15) / base, 1.)
            pooled = base * ratio ** species_weight / species_prior
            raw = (pooled / pooled.sum()).astype(np.float32)
        if support:
            # Shrink the *difference* between conditional log probabilities. Raw
            # logits have an arbitrary species-wide offset that would bias small classes.
            base_ga = np.log(np.maximum((gender[:, None] * age[None, :])[cls_ga], 1e-12))
            diff = (_within_species(head, species, len(species_prior))
                    - _within_species(base_ga, species, len(species_prior)))
            head = (base_ga + trust * diff).astype(np.float32)
        adjusted[k] = head
        scores[k] = (bg, person, raw, gender, age)
    return adjusted, scores


def calibrate_head(path, frozen, logits, predictions, schema, scoring, power, species_weight, support=0.):
    if power == species_weight == support == 0:
        return logits, predictions
    from pbiomon_cascade_eval import species_prior_weights

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["metadata"].get("task", "exact") != "exact":
        raise ValueError("Frequency correction requires a global exact classifier")
    counts = json.loads((frozen / "class-counts.json").read_bytes())["train"]
    prior = species_prior_weights(schema, counts["images"], scoring["species_prior_power"])
    if prior is None:
        prior = np.ones(schema["nc_sp"])
    sampled = state["counts"].numpy()
    boxes = np.array([counts["boxes"].get(str(i), 0) for i in range(len(sampled))])
    return adjust_head_prior(logits, predictions, sampled, state["metadata"]["sample"]["cap"],
                             boxes, np.array(schema["cls_to_sp"]), prior, power, species_weight, support=support,
                             cls_ga=(np.array(schema["cls_to_g"]), np.array(schema["cls_to_a"])))


def neighbor_evidence(train, labels, query, species, probabilities):
    """Yield bounded log ratios of local to sampled class frequency within a species.

    Inputs consist only of unit vectors, bank labels, schema and predicted probabilities.
    The bank is small per species. Bound peak memory also for very large query sets.
    """
    train_sp = species[labels]
    sizes = np.bincount(labels, minlength=len(species))
    relevant = np.argwhere(probabilities >= .10)
    for sid in np.unique(relevant[:, 1]):
        bank = np.flatnonzero(train_sp == sid)
        classes = np.unique(labels[bank])
        if len(classes) < 2 or len(bank) < 25:
            continue
        vectors = train[bank]
        indices = relevant[relevant[:, 1] == sid, 0]
        for start in range(0, len(indices), 2048):
            idx = indices[start:start + 2048]
            sim, neighbors = torch.topk(query[idx] @ vectors.T, k=24, dim=1)
            weights = (sim / .04).softmax(1).numpy()
            local = labels[bank[neighbors.numpy()]]
            for c in classes:
                mass = (weights * (local == c)).sum(1)
                rate = sizes[c] / len(bank)
                yield idx, c, np.clip(np.log(.35 + .65 * mass / rate), -1., 2.).astype(np.float32)


def neighbor_prior(schema, boxes, mode):
    """Add a smoothed, train-only log prior before pooling the two heads."""
    sp = np.array(schema["cls_to_sp"])
    group = 4 * sp + np.array(schema["cls_to_a"])
    counts = np.array([int(boxes[str(i)]) for i in range(len(sp))])
    age = np.bincount(group, weights=counts)[group]
    terms = {"age": np.log(age + 5), "exact": np.log(counts + 5)}
    if mode == "mixed":
        return (.5 * (terms["age"] + terms["exact"])).astype(np.float32)
    return terms[mode].astype(np.float32)


@torch.inference_mode()
def add_neighbors(path, directory, frozen, features, keys, logits, predictions, schema, scoring, strength,
                  prior_mode=None):
    """Use the very same train-only shards as the fitted head and no additional encoder pass."""
    from pbiomon_cascade_eval import species_prior_weights

    start = time.monotonic()
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Neighbor evidence weight must be finite and positive")
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    info, train, labels = load_training(directory, frozen, meta["checkpoint_sha256"])
    if (info != meta["sample"] or meta.get("task", "exact") != "exact"
            or len(features) != len(keys) or not torch.equal(
                torch.bincount(labels, minlength=len(state["counts"])), state["counts"])):
        raise ValueError("Neighbor bank must match the exact classifier's training sample")
    counts = json.loads((frozen / "class-counts.json").read_bytes())["train"]
    prior = species_prior_weights(schema, counts["images"], scoring["species_prior_power"])
    prob = np.stack([predictions[k][2] for k in keys])
    if prior is not None:
        prob = prob * prior
    prob /= prob.sum(1, keepdims=True)

    def unit(x):
        return nn.functional.normalize(normalized_features(x, state["center"], state["scale"]), dim=1)

    query = unit(torch.from_numpy(features))
    train = unit(train)
    ready = time.monotonic()
    species = np.array(schema["cls_to_sp"])
    updated = np.stack([logits[k] for k in keys])
    for idx, c, evidence in neighbor_evidence(train, labels.numpy(), query, species, prob):
        updated[idx, c] += strength * evidence
    if prior_mode:
        updated += neighbor_prior(schema, counts["boxes"], prior_mode)
    print(f"[neighbors] bank={len(train)} queries={len(keys)} setup={ready-start:.2f}s "
          f"lookup={time.monotonic()-ready:.2f}s", flush=True)
    return dict(zip(keys, updated))


@torch.inference_mode()
def exact_logits(head_path, features, keys, checkpoint_sha256, frozen, *, predictions=None):
    """Score already extracted crops. Ground truth never enters the classifier."""
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    info = head["metadata"]["sample"]
    if (info["split"] != "train" or info["registry_sha256"] != checksum(frozen / "classes.json")
            or info["train_sha256"] != checksum(frozen / "train.txt")
            or head["metadata"]["checkpoint_sha256"] != checkpoint_sha256):
        raise ValueError("Classifier and feature inputs do not match")
    if len(features) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("Feature to proposal alignment failed")
    logits = []
    for batch in torch.from_numpy(features).split(1024):
        x = normalized_features(batch, head["center"], head["scale"])
        logits.append(nn.functional.linear(x, head["weight"], head["bias"]))
    out = torch.cat(logits)
    # A species with missing labels must not get a randomly initialized logit.
    registry = json.loads((frozen / "classes.json").read_bytes())
    species = torch.tensor(build_attribute_schema(registry)["cls_to_sp"])
    unsupported = torch.isin(species, species[head["counts"] == 0])
    out[:, unsupported] = 0.
    if head["metadata"].get("task") == "age":
        if predictions is None:
            raise ValueError("Age-only scoring requires aligned original gender probabilities")
        gender = torch.tensor(build_attribute_schema(registry)["cls_to_g"])
        original = torch.as_tensor(np.stack([predictions[k][3] for k in keys])).float()
        out += original.clamp_min(1e-12).log()[:, gender]
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite classifier output")
    return dict(zip(keys, out.numpy()))


def fit_age(x, y, schema, epochs):
    """Learn shared and species-specific age contrasts without cross-species negatives."""
    device = x.device
    nc, dim = schema["nc_sp"], x.shape[1]
    sp = torch.tensor(schema["cls_to_sp"], device=device)
    age = torch.tensor(schema["cls_to_a"], device=device)
    n = torch.bincount(4 * sp[y] + age[y], minlength=nc * 4).reshape(nc, 4)
    use = ((n > 0).sum(1) > 1)[sp[y]]
    if not use.any():
        raise ValueError("Expected multiple age states in at least one species")
    s, a = sp[y[use]], age[y[use]]
    x = x[use]
    # Remove the species mean, and fold the centering back into the bias for inference.
    mean = x.new_zeros(nc, dim).index_add_(0, s, x) / n.sum(1, keepdim=True).clamp_min(1)
    x = x - mean[s]
    shared = nn.Parameter(x.new_zeros(4, dim))
    local = nn.Parameter(x.new_zeros(nc, 4, dim))
    optimizer = torch.optim.AdamW([shared, local], lr=.001, weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    # Discount very small age cells when estimating the species-specific direction.
    strength = .5 * (n.float() / (n + 32)).sqrt()
    prior = .5 * n.clamp_min(1).float().log()
    losses = []
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(len(x), device=device).split(512):
            species = s[idx]
            z = nn.functional.dropout(x[idx], p=.2, training=True)
            residual = torch.bmm(local[species], z.unsqueeze(2)).squeeze(2)
            logits = z @ shared.T + strength[species] * residual + prior[species]
            logits = logits.masked_fill(n[species] == 0, -torch.inf)
            loss = nn.functional.cross_entropy(logits, a[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        losses.append(total / len(x))
        print(f"[age head] epoch={epoch+1} loss={losses[-1]:.5f}", flush=True)
    with torch.no_grad():
        weight = shared[age] + strength[sp, age, None] * local[sp, age]
        bias = prior[sp, age] - (weight * mean[sp]).sum(1)
    return weight, bias, losses, len(x)


def fit(args):
    """Fit a global exact classifier. This command takes no validation data or scores."""
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = checksum(args.checkpoint)
    info, x, y = load_training(args.features or args.work, args.frozen, checkpoint)
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    x, y = x.to(device).float(), y.to(device)
    counts = torch.bincount(y, minlength=len(registry))
    if int((counts > 0).sum()) != info["classes"]:
        raise ValueError("Image decode failures eliminated a training class")
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(.01)
    x = normalized_features(x, center, scale)
    if args.task == "age":
        weight, bias, losses, used = fit_age(x, y, build_attribute_schema(registry), args.epochs)
    else:
        weight, bias, losses = fit_global(x, y, counts, info["cap"], args.epochs)
        used = len(y)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite training loss")
    metadata = dict(sample=info, checkpoint_sha256=checkpoint, task=args.task, used=used,
                    decode_failures=info["selected"] - len(y), loss=losses, seed=args.seed)
    write_json(args.work / "fit.json", metadata)
    state = dict(weight=weight.detach().cpu(), bias=bias.detach().cpu(), center=center.cpu(),
                 scale=scale.cpu(), counts=counts.cpu(), metadata=metadata)
    torch.save(state, args.work / "head.pt")


def fit_global(x, y, counts, cap, epochs):
    head = nn.Linear(x.shape[1], len(counts)).to(x.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    # Temper imbalance after capping the dominant classes. No held-out frequencies.
    weights = (cap / counts.clamp_min(1).float()).sqrt().clamp_max(5.)
    losses = []
    for epoch in range(epochs):
        total = 0.
        for ids in torch.randperm(len(y), device=x.device).split(1024):
            logits = head(nn.functional.dropout(x[ids], p=.2, training=True))
            loss = nn.functional.cross_entropy(logits, y[ids], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        sched.step()
        losses.append(total / len(y))
        print(f"[exact head] epoch={epoch+1} loss={losses[-1]:.5f}", flush=True)
    return head.weight, head.bias, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    stages = parser.add_subparsers(dest="command", required=True)
    sample = stages.add_parser("prepare")
    sample.add_argument("--index", type=Path, required=True)
    sample.add_argument("--cap", type=int, default=512)
    encode = stages.add_parser("extract")
    encode.add_argument("--checkpoint", type=Path, required=True)
    encode.add_argument("--cache-dir")
    encode.add_argument("--workers", type=int, default=4)
    train = stages.add_parser("fit")
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--task", choices=["exact", "age"], default="exact")
    train.add_argument("--features", type=Path, help="Read previously extracted training shards without changing them")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        if any(args.work.glob("sample.*")):
            raise FileExistsError("Use a fresh sample directory")
        prepare(args)
    elif args.command == "extract":
        extract(args)
    else:
        if args.epochs < 1 or (args.work / "head.pt").exists():
            raise ValueError("Expected a positive epoch budget and a fresh head")
        fit(args)


if __name__ == "__main__":
    main()
