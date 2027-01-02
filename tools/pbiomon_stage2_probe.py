#!/usr/bin/env python3
"""Train an exact-label linear classifier on frozen Stage-2 features, using train crops only."""

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path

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


@torch.inference_mode()
def exact_logits(head_path, features, keys, checkpoint_sha256, frozen):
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
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite classifier output")
    return dict(zip(keys, out.numpy()))


def fit(args):
    """Fit a global exact classifier. This command takes no validation data or scores."""
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = checksum(args.checkpoint)
    info, x, y = load_training(args.work, args.frozen, checkpoint)
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    x, y = x.to(device).float(), y.to(device)
    counts = torch.bincount(y, minlength=len(registry))
    if int((counts > 0).sum()) != info["classes"]:
        raise ValueError("Image decode failures eliminated a training class")
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(.01)
    x = normalized_features(x, center, scale)
    head = nn.Linear(x.shape[1], len(registry)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    # Temper imbalance after capping the dominant classes. No held-out frequencies.
    weights = (info["cap"] / counts.clamp_min(1).float()).sqrt().clamp_max(5.)
    losses = []
    for epoch in range(args.epochs):
        total = 0.
        for ids in torch.randperm(len(y), device=device).split(1024):
            logits = head(nn.functional.dropout(x[ids], p=.2, training=True))
            loss = nn.functional.cross_entropy(logits, y[ids], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        sched.step()
        losses.append(total / len(y))
        print(f"[exact head] epoch={epoch+1} loss={losses[-1]:.5f}", flush=True)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite training loss")
    metadata = dict(sample=info, checkpoint_sha256=checkpoint, used=len(y), skipped=info["selected"] - len(y),
                    loss=losses, seed=args.seed)
    write_json(args.work / "fit.json", metadata)
    state = dict(weight=head.weight.detach().cpu(), bias=head.bias.detach().cpu(), center=center.cpu(),
                 scale=scale.cpu(), counts=counts.cpu(), metadata=metadata)
    torch.save(state, args.work / "head.pt")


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
