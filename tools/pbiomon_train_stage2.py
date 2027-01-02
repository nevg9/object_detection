#!/usr/bin/env python3
"""Multi-GPU DDP trainer for Pbiomon Stage-2 fine-grained wildlife cascade classifier."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from pbiomon_attr_head import (
    aggregate_species_train_counts,
    build_attribute_schema,
    compute_age_direction_weights,
)
from pbiomon_augment import CameraTrapDegrade
from pbiomon_cascade_eval import evaluate_cascade_records, infer_stage2_on_proposals
from pbiomon_crop_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    extract_square_crop,
    is_night_ir_bgr,
    label_path_for_image,
    read_jsonl_gz,
    write_jsonl_gz,
    yolo_label_to_xyxy,
)
from pbiomon_stage2_model import (
    SUPPORTED_BACKBONES,
    Stage2CascadeClassifier,
    Stage2MultiTaskLoss,
    build_stage2_from_registry,
)
from pbiomon_stage2_sampling import source_age_weights, weighted_draws

DEPLOYMENT_SCORING = dict(alpha=1.0, beta=0.0, species_prior_power=0.5, attribute_score_power=0.65)


def build_or_load_train_box_index(
    frozen_dir: Path,
    cache_path: Path,
    registry: list[dict[str, Any]],
    *,
    max_images: int = 0,
) -> list[dict[str, Any]]:
    """Index all GT boxes in frozen/train.txt (no image pixel reads; fast normalized coords)."""
    if cache_path.is_file():
        return read_jsonl_gz(cache_path)

    schema = build_attribute_schema(registry)
    cls_to_sp = schema["cls_to_sp"]
    cls_to_g = schema["cls_to_g"]
    cls_to_a = schema["cls_to_a"]

    train_list = []
    for line in (frozen_dir / "train.txt").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        p = Path(s)
        train_list.append(p if p.is_absolute() else (frozen_dir / p))
    if max_images > 0:
        train_list = train_list[:max_images]

    items: list[dict[str, Any]] = []
    for img_path in train_list:
        lbl_path = label_path_for_image(img_path)
        if not lbl_path.is_file():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if not (0 <= cid < len(cls_to_sp)):
                continue
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            if bw <= 0 or bh <= 0:
                continue
            items.append({
                "image": str(img_path),
                "norm_xywh": [round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5)],
                "sp_id": int(cls_to_sp[cid]),
                "g_id": int(cls_to_g[cid]),
                "a_id": int(cls_to_a[cid]),
                "is_bg": False,
            })

    write_jsonl_gz(cache_path, items)
    return items


def load_hard_negatives(path: Path | None, bg_class_id: int) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for row in read_jsonl_gz(path):
        img = row["image"]
        w = max(float(row["w"]), 1.0)
        h = max(float(row["h"]), 1.0)
        for hn in row.get("hard_negatives") or []:
            x1, y1, x2, y2 = hn["xyxy"]
            xc = 0.5 * (x1 + x2) / w
            yc = 0.5 * (y1 + y2) / h
            bw = max(x2 - x1, 2.0) / w
            bh = max(y2 - y1, 2.0) / h
            out.append({
                "image": img,
                "norm_xywh": [round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5)],
                "sp_id": int(bg_class_id),
                "g_id": 0,
                "a_id": 0,
                "is_bg": True,
            })
    return out


def load_person_crops(path: Path | None, person_class_id: int) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for row in read_jsonl_gz(path):
        img = row["image"]
        w = max(float(row["w"]), 1.0)
        h = max(float(row["h"]), 1.0)
        for pb in row.get("person_boxes") or []:
            x1, y1, x2, y2 = pb["xyxy"]
            xc = 0.5 * (x1 + x2) / w
            yc = 0.5 * (y1 + y2) / h
            bw = max(x2 - x1, 2.0) / w
            bh = max(y2 - y1, 2.0) / h
            out.append({
                "image": img,
                "norm_xywh": [round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5)],
                "sp_id": int(person_class_id),
                "g_id": 0,
                "a_id": 0,
                "is_bg": False,
                "is_person": True,
            })
    return out


def sample_balanced_epoch_indices(
    pos_items: list[dict[str, Any]],
    neg_items: list[dict[str, Any]],
    *,
    samples_per_epoch: int,
    bg_ratio: float,
    sqrt_power: float,
    seed: int,
    epoch: int,
    person_items: list[dict[str, Any]] | None = None,
    person_ratio: float = 0.0,
    replacement_weights: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Build deterministic SQRT species-balanced epoch sample list of (pool_id, item_index).

    pool_id: 0 = animal GT, 1 = hard BG negative, 2 = person crop.
    """
    rng = np.random.default_rng(int(seed) + int(epoch) * 1009)
    n_neg_target = int(round(samples_per_epoch * bg_ratio)) if neg_items else 0
    n_person_target = int(round(samples_per_epoch * person_ratio)) if (person_items and person_ratio > 0.0) else 0
    n_pos_target = max(samples_per_epoch - n_neg_target - n_person_target, 1)

    by_sp: dict[int, list[int]] = defaultdict(list)
    for idx, it in enumerate(pos_items):
        by_sp[int(it["sp_id"])].append(idx)

    sp_ids = sorted(by_sp.keys())
    sp_counts = np.array([len(by_sp[s]) for s in sp_ids], dtype=np.float64)
    sp_weights = np.power(sp_counts, float(sqrt_power))
    sp_weights /= sp_weights.sum()

    chosen_sp = rng.choice(len(sp_ids), size=n_pos_target, replace=True, p=sp_weights)
    epoch_list: list[tuple[int, int]] = []
    for sp_slot in chosen_sp:
        pool = by_sp[sp_ids[int(sp_slot)]]
        pick = pool[int(rng.integers(0, len(pool)))]
        epoch_list.append((0, pick))

    if n_neg_target > 0 and neg_items:
        neg_picks = rng.integers(0, len(neg_items), size=n_neg_target)
        for ni in neg_picks:
            epoch_list.append((1, int(ni)))

    if n_person_target > 0 and person_items:
        per_picks = rng.integers(0, len(person_items), size=n_person_target)
        for pi in per_picks:
            epoch_list.append((2, int(pi)))

    rng.shuffle(epoch_list)
    if replacement_weights is not None:
        weighted_draws(epoch_list, by_sp, pos_items, replacement_weights, seed, epoch)
    return epoch_list


class SpeciesCycles:
    """Replace only animal draws, preserving every species slot and both negative pools."""

    def __init__(self, pos_items: list[dict[str, Any]], seed: int, weights: np.ndarray | None = None):
        self.species = np.array([item["sp_id"] for item in pos_items], dtype=np.int64)
        pools = defaultdict(list)
        for index, sp in enumerate(self.species):
            pools[int(sp)].append(index)
        self.rng = np.random.default_rng(seed)
        self.weights = weights
        self.pools = {sp: np.asarray(pools[sp]) for sp in sorted(pools)}
        for pool in self.pools.values():
            self._shuffle(pool)
        self.offset = defaultdict(int)
        self.draws = defaultdict(int)

    def _shuffle(self, pool):
        if self.weights is None:
            self.rng.shuffle(pool)
        else:
            # An exponential race gives weighted ordering without replacement.
            keys = self.rng.exponential(size=len(pool)) / self.weights[pool]
            pool[:] = pool[np.argsort(keys)]

    @property
    def unique_boxes(self) -> int:
        return sum(min(len(pool), self.draws[sp]) for sp, pool in self.pools.items())

    def apply(self, indices: list[tuple[int, int]], global_batch_size: int) -> list[tuple[int, int]]:
        # All ranks advance identical cursors. Never consume boxes in the drop_last tail.
        usable = len(indices) // global_batch_size * global_batch_size
        if not usable:
            raise ValueError("Cycle sampling requires at least one complete global batch")
        result = indices[:usable]
        for i, (pool_id, idx) in enumerate(result):
            if pool_id != 0:
                continue
            sp = int(self.species[idx])
            pool = self.pools[sp]
            cursor = self.offset[sp]
            if cursor == len(pool):
                self._shuffle(pool)
                cursor = 0
            result[i] = (0, int(pool[cursor]))
            self.offset[sp] = cursor + 1
            self.draws[sp] += 1
        return result


class Stage2CropTrainDataset(Dataset):
    """On-the-fly full-res crop dataset with box jitter, camera-trap degradation, and RandomErasing."""

    def __init__(
        self,
        pos_items: list[dict[str, Any]],
        neg_items: list[dict[str, Any]],
        epoch_indices: list[tuple[int | bool, int]],
        *,
        person_items: list[dict[str, Any]] | None = None,
        out_size: int = 224,
        context_margin: float = 0.12,
        jitter: float = 0.10,
        camera_trap_aug: bool = True,
        random_erasing_prob: float = 0.15,
        seed: int = 0,
    ):
        self.pos_items = pos_items
        self.neg_items = neg_items
        self.person_items = person_items or []
        self.epoch_indices = epoch_indices
        self.out_size = int(out_size)
        self.context_margin = float(context_margin)
        self.jitter = float(jitter)
        self.random_erasing_prob = float(random_erasing_prob)
        self.seed = int(seed)
        self.degrade = CameraTrapDegrade() if camera_trap_aug else None

    def __len__(self) -> int:
        return len(self.epoch_indices)

    def __getitem__(self, idx: int):
        pool_id, item_idx = self.epoch_indices[idx]
        if pool_id is True or pool_id == 1:
            item = self.neg_items[item_idx]
        elif pool_id == 2:
            item = self.person_items[item_idx]
        else:
            item = self.pos_items[item_idx]
        rng = np.random.default_rng(self.seed + idx * 17 + item_idx)

        img_bgr = cv2.imread(item["image"])
        if img_bgr is None:
            img_bgr = np.zeros((256, 256, 3), dtype=np.uint8)
        h_img, w_img = img_bgr.shape[:2]
        xc, yc, bw, bh = item["norm_xywh"]
        x1 = (xc - 0.5 * bw) * w_img
        y1 = (yc - 0.5 * bh) * h_img
        x2 = (xc + 0.5 * bw) * w_img
        y2 = (yc + 0.5 * bh) * h_img

        is_ir = is_night_ir_bgr(img_bgr)
        rgb, meta = extract_square_crop(
            img_bgr,
            (x1, y1, x2, y2),
            context_margin=self.context_margin,
            jitter=self.jitter,
            rng=rng,
            out_size=self.out_size,
            is_ir=is_ir,
        )

        # Horizontal flip (valid for ground-level wildlife camera traps)
        if float(rng.random()) < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])

        # Camera-trap pixel degradation (ToGray / Blur / Noise / Gamma / CLAHE / JPEG)
        if self.degrade is not None:
            bgr_crop = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            bgr_crop = self.degrade({"img": bgr_crop})["img"]
            rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
            # Re-check IR flag after ToGray so metadata matches the augmented crop
            if float(is_night_ir_bgr(bgr_crop)) > 0.5:
                meta[4] = 1.0

        # Mild brightness/contrast jitter
        if float(rng.random()) < 0.4:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-12.0, 12.0))
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        tensor = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        # Random erasing on crop background/occlusion to prevent overfitting crop context
        if self.random_erasing_prob > 0.0 and float(rng.random()) < self.random_erasing_prob:
            eh = int(rng.uniform(0.08, 0.25) * self.out_size)
            ew = int(rng.uniform(0.08, 0.25) * self.out_size)
            ey = int(rng.integers(0, max(1, self.out_size - eh)))
            ex = int(rng.integers(0, max(1, self.out_size - ew)))
            tensor[ey : ey + eh, ex : ex + ew, :] = 0.0

        tensor = np.transpose(tensor, (2, 0, 1))
        return (
            torch.from_numpy(tensor),
            torch.from_numpy(meta),
            torch.tensor(int(item["sp_id"]), dtype=torch.long),
            torch.tensor(int(item["g_id"]), dtype=torch.long),
            torch.tensor(int(item["a_id"]), dtype=torch.long),
        )


def update_ema(ema_model: Stage2CascadeClassifier, src_model: Stage2CascadeClassifier, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
            p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
        for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
            b_ema.copy_(b_src)


def build_optimizer(
    model: Stage2CascadeClassifier,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "logit_scale" in name
        is_bb = name.startswith("backbone.")
        if is_bb:
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (hd_no_decay if is_no_decay else hd_decay).append(p)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay, "base_lr": backbone_lr})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "base_lr": backbone_lr})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay, "base_lr": head_lr})
    if hd_no_decay:
        groups.append({"params": hd_no_decay, "lr": head_lr, "weight_decay": 0.0, "base_lr": head_lr})
    return torch.optim.AdamW(groups)


def set_cosine_lr(optimizer: torch.optim.Optimizer, step: int, total_steps: int, warmup_steps: int, min_mult: float = 0.02) -> None:
    if step < warmup_steps:
        mult = max(float(step + 1) / max(warmup_steps, 1), 0.05)
    else:
        prog = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        mult = min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * mult


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="dinov2-reg-base")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--hard-negatives", type=Path, default=None)
    parser.add_argument("--person-crops", type=Path, default=None)
    parser.add_argument("--person-ratio", type=float, default=0.06)
    parser.add_argument("--archive-proposals", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--context-margin", type=float, default=0.12)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=160000)
    parser.add_argument("--bg-ratio", type=float, default=0.15)
    parser.add_argument("--sqrt-power", type=float, default=0.5)
    parser.add_argument("--species-cycles", action="store_true",
                        help="Shuffle each species without replacement across epochs before rank sharding")
    parser.add_argument("--source-age-sampling", action="store_true",
                        help="Use bounded source/age/capture weights within each species")
    parser.add_argument("--gender-known-weight", type=float, default=0.35)
    parser.add_argument("--age-known-weight", type=float, default=0.35)
    parser.add_argument("--joint-weight", type=float, default=0.0)
    parser.add_argument("--score-deployment", action="store_true",
                        help="Also score the same predictions with the fixed single-pass Cascade v2 settings")
    parser.add_argument("--batch-per-gpu", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=4e-4)
    parser.add_argument("--backbone-lr", type=float, default=4e-5)
    parser.add_argument("--freeze-head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--logit-adj-tau", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-interval", type=int, default=2)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Seed the random heads as well as the sampler. DDP replicas must start alike.
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        dist.init_process_group(backend="nccl", timeout=dt.timedelta(minutes=30))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    leader = rank == 0

    args.out.mkdir(parents=True, exist_ok=True)
    registry = json.loads((args.frozen / "classes.json").read_bytes())
    schema = build_attribute_schema(registry)
    train_class_counts = json.loads((args.frozen / "class-counts.json").read_bytes())["train"]["images"]
    sp_counts = aggregate_species_train_counts(train_class_counts, schema["cls_to_sp"], schema["nc_sp"])
    age_weights = compute_age_direction_weights(train_class_counts, schema["cls_to_a"], power=0.25)

    # Index GT boxes on rank 0 first, then broadcast readiness
    box_cache = args.out / "train_boxes_index.jsonl.gz"
    if leader:
        t0 = time.time()
        pos_items = build_or_load_train_box_index(args.frozen, box_cache, registry)
        print(f"[stage2] Indexed {len(pos_items)} positive train boxes in {time.time()-t0:.1f}s", flush=True)
        if args.source_age_sampling:
            np.save(args.out / "source_age_weights.npy", source_age_weights(pos_items, args.frozen))
    if is_ddp:
        dist.barrier()
    if not leader:
        pos_items = build_or_load_train_box_index(args.frozen, box_cache, registry)
    weights = None
    if args.source_age_sampling:
        weights = np.load(args.out / "source_age_weights.npy", mmap_mode="r", allow_pickle=False)
        if weights.shape != (len(pos_items),):
            raise ValueError("Strata and training box index sizes differ")
    neg_items = load_hard_negatives(args.hard_negatives, bg_class_id=schema["nc_sp"])
    person_items = load_person_crops(args.person_crops, person_class_id=schema["nc_sp"] + 1)
    num_extra_classes = 2 if person_items else 1
    if leader:
        print(
            f"[stage2] backbone={args.backbone} pos={len(pos_items)} hard_neg={len(neg_items)} "
            f"person={len(person_items)} extra_cls={num_extra_classes} "
            f"world={world_size} batch_per_gpu={args.batch_per_gpu}",
            flush=True,
        )

    # Load pretrained model (rank 0 first so cache is populated cleanly)
    if leader:
        model = build_stage2_from_registry(
            registry,
            backbone_name=args.backbone,
            pretrained=True,
            cache_dir=args.cache_dir,
            dropout=args.dropout,
            num_extra_classes=num_extra_classes,
        )
    if is_ddp:
        dist.barrier()
    if not leader:
        model = build_stage2_from_registry(
            registry,
            backbone_name=args.backbone,
            pretrained=True,
            cache_dir=args.cache_dir,
            dropout=args.dropout,
            num_extra_classes=num_extra_classes,
        )
    model.set_priors(sp_counts, age_weights)

    def _load_state_with_extra_expand(target_model: Stage2CascadeClassifier, state: dict[str, torch.Tensor]) -> str:
        cur = target_model.state_dict()
        # Allow seamless 432-class (v1) -> 433-class (v2 + person) warm-start transfer
        expanded = False
        patched = dict(state)
        for key in ("sp_weight", "sp_bias", "sp_log_prior"):
            if key in patched and key in cur and patched[key].shape != cur[key].shape:
                if patched[key].shape[0] < cur[key].shape[0] and patched[key].shape[1:] == cur[key].shape[1:]:
                    buf = cur[key].clone()
                    buf[: patched[key].shape[0]] = patched[key]
                    patched[key] = buf
                    expanded = True
        target_model.load_state_dict(patched, strict=True)
        return "expanded_432_to_433" if expanded else "exact"

    if args.resume_from is not None and args.resume_from.is_file():
        r_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        mode_tag = _load_state_with_extra_expand(model, r_ckpt["model_state_dict"])
        if leader:
            print(f"[stage2] Loaded warm-start weights ({mode_tag}) from {args.resume_from} (ep={r_ckpt.get('epoch')})", flush=True)
    model.to(device)

    ema_model = copy.deepcopy(model).eval()
    if args.resume_from is not None and args.resume_from.is_file():
        r_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        if "ema_state_dict" in r_ckpt:
            _load_state_with_extra_expand(ema_model, r_ckpt["ema_state_dict"])
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = Stage2MultiTaskLoss(
        model,
        logit_adj_tau=args.logit_adj_tau,
        label_smoothing=args.label_smoothing,
        gender_known_weight=args.gender_known_weight,
        age_known_weight=args.age_known_weight,
        joint_weight=args.joint_weight,
        # Explicit "无法区分" remains a legal label. Nulls are not supervised jointly.
        annotated_classes=[bool(r.get("gender") and r.get("age")) for r in registry],
    )

    archive_records = read_jsonl_gz(args.archive_proposals) if (leader and args.archive_proposals and args.archive_proposals.is_file()) else None
    if leader and archive_records is not None:
        has_s1_species = any(
            int(p.get("sp_id", -1)) >= 0
            for r in archive_records
            for p in (r.get("proposals") or [])
        )
        if has_s1_species:
            s1_base = evaluate_cascade_records(archive_records, None, schema=schema, train_class_counts=train_class_counts)
            print(
                f"[Stage-1 Archive Baseline] Exact mAP50={s1_base['exact_1283']['mAP50']:.4f} "
                f"mAP95={s1_base['exact_1283']['mAP50-95']:.4f} wAP50={s1_base['exact_1283']['wAP50']:.4f} "
                f"sp_mAP50={s1_base['species_431']['mAP50']:.4f} "
                f"G={s1_base['attributes_at_025']['gender_acc']} A={s1_base['attributes_at_025']['age_acc']}",
                flush=True,
            )
            (args.out / "stage1-baseline.json").write_text(json.dumps(s1_base, indent=2) + "\n", encoding="utf-8")
        else:
            n_props = sum(len(r.get("proposals") or []) for r in archive_records)
            print(
                f"[Stage-1 Archive Proposals] Class-agnostic 2-class Stage-1 ({len(archive_records)} imgs, "
                f"{n_props} proposals); skipping 1283-class S1 baseline.",
                flush=True,
            )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    config_payload = {
        "backbone": args.backbone,
        "imgsz": args.imgsz,
        "context_margin": args.context_margin,
        "embed_dim": model.embed_dim,
        "sp_emb_dim": model.sp_emb_dim,
        "epochs": args.epochs,
        "freeze_epochs": args.freeze_epochs,
        "samples_per_epoch": args.samples_per_epoch,
        "bg_ratio": args.bg_ratio,
        "person_ratio": args.person_ratio if person_items else 0.0,
        "num_extra_classes": num_extra_classes,
        "sqrt_power": args.sqrt_power,
        "species_cycles": args.species_cycles,
        "source_age_sampling": args.source_age_sampling,
        "gender_known_weight": args.gender_known_weight,
        "age_known_weight": args.age_known_weight,
        "joint_weight": args.joint_weight,
        "model_seed": args.seed,
        "sampling_seed": args.seed,
        "deployment_scoring": DEPLOYMENT_SCORING if args.score_deployment else None,
        "logit_adj_tau": args.logit_adj_tau,
        "label_smoothing": args.label_smoothing,
        "dropout": args.dropout,
    }

    cycles = SpeciesCycles(pos_items, args.seed, weights) if args.species_cycles else None
    # Independent dropout and worker streams after initializing the same model.
    torch.manual_seed(args.seed + rank)
    best_metric = best_deployment = best_exact50 = -1.0
    optimizer = None
    ddp_model = None
    phase_steps = 0
    phase_step = 0
    phase_warmup = 0

    for epoch in range(1, args.epochs + 1):
        in_freeze = epoch <= args.freeze_epochs
        if epoch == 1 or epoch == args.freeze_epochs + 1:
            model.set_backbone_trainable(not in_freeze)
            if is_ddp:
                ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
            else:
                ddp_model = model
            optimizer = build_optimizer(
                model,
                backbone_lr=0.0 if in_freeze else args.backbone_lr,
                head_lr=args.freeze_head_lr if in_freeze else args.head_lr,
                weight_decay=args.weight_decay,
            )
            rem_epochs = args.freeze_epochs if in_freeze else max(args.epochs - args.freeze_epochs, 1)
            steps_per_ep = max(args.samples_per_epoch // (args.batch_per_gpu * world_size), 1)
            phase_steps = rem_epochs * steps_per_ep
            phase_warmup = max(int(steps_per_ep * (0.3 if in_freeze else 0.5)), 1)
            phase_step = 0
            if leader:
                tag = "PHASE-1 (FROZEN BACKBONE)" if in_freeze else "PHASE-2 (FULL FINE-TUNE)"
                print(f"=== Entering {tag} at Epoch {epoch}/{args.epochs} ===", flush=True)

        full_indices = sample_balanced_epoch_indices(
            pos_items,
            neg_items,
            samples_per_epoch=args.samples_per_epoch,
            bg_ratio=args.bg_ratio,
            sqrt_power=args.sqrt_power,
            seed=args.seed,
            epoch=epoch,
            person_items=person_items,
            person_ratio=args.person_ratio if person_items else 0.0,
            replacement_weights=weights if cycles is None else None,
        )
        if cycles is not None:
            full_indices = cycles.apply(full_indices, args.batch_per_gpu * world_size)
            if leader:
                print(f"[cycles] epoch={epoch} cumulative_unique_boxes={cycles.unique_boxes}/{len(pos_items)} "
                      f"global_slots={len(full_indices)}", flush=True)
        # Deterministic rank sharding
        shard_indices = full_indices[rank::world_size]
        ds = Stage2CropTrainDataset(
            pos_items,
            neg_items,
            shard_indices,
            person_items=person_items,
            out_size=args.imgsz,
            context_margin=args.context_margin,
            jitter=0.10,
            camera_trap_aug=(epoch <= args.epochs - 2),
            random_erasing_prob=0.15 if epoch <= args.epochs - 2 else 0.0,
            seed=args.seed + epoch * 9973 + rank * 37,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_per_gpu,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            persistent_workers=False,
        )

        ddp_model.train()
        ep_t0 = time.time()
        loss_sums = defaultdict(float)
        n_steps = 0

        for step_idx, (imgs, metas, t_sp, t_g, t_a) in enumerate(loader):
            set_cosine_lr(optimizer, phase_step, phase_steps, phase_warmup)
            phase_step += 1

            imgs = imgs.to(device, non_blocking=True)
            metas = metas.to(device, non_blocking=True)
            t_sp = t_sp.to(device, non_blocking=True)
            t_g = t_g.to(device, non_blocking=True)
            t_a = t_a.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = ddp_model(imgs, metas)
                loss, m_dict = criterion(preds, t_sp, t_g, t_a)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            update_ema(ema_model, model, decay=0.98 if in_freeze else args.ema_decay)
            for k, v in m_dict.items():
                loss_sums[k] += v
            n_steps += 1

            if leader and ((step_idx + 1) % 100 == 0 or step_idx + 1 == len(loader)):
                elapsed = time.time() - ep_t0
                rate = (n_steps * args.batch_per_gpu * world_size) / max(elapsed, 1e-3)
                lrs = "/".join(f"{g['lr']:.1e}" for g in optimizer.param_groups[:2])
                joint_msg = f" joint={loss_sums['loss_joint']/n_steps:.4f}" if args.joint_weight else ""
                print(
                    f"[S2 Ep{epoch:02d}/{args.epochs}] step {step_idx+1}/{len(loader)} | "
                    f"tot={loss_sums['loss_total']/n_steps:.4f} sp={loss_sums['loss_sp']/n_steps:.4f} "
                    f"g={loss_sums['loss_g']/n_steps:.4f} a={loss_sums['loss_a']/n_steps:.4f} | "
                    f"lr={lrs} | speed={rate:.0f} crops/s{joint_msg}",
                    flush=True,
                )

        if is_ddp:
            dist.barrier()

        # Archive Cascade evaluation on rank 0
        should_eval = archive_records is not None and (
            epoch == args.epochs or epoch == args.freeze_epochs or (epoch % args.eval_interval == 0)
        )
        if leader:
            ckpt_payload = {
                "epoch": epoch,
                "config": config_payload,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
            }
            torch.save(ckpt_payload, args.out / "last_stage2.pt")

            if should_eval:
                ev_t0 = time.time()
                s2_preds = infer_stage2_on_proposals(
                    ema_model,
                    archive_records,
                    out_size=args.imgsz,
                    context_margin=args.context_margin,
                    batch_size=128,
                    workers=args.workers,
                    device=device,
                )
                # Evaluate both pure Stage-2 (beta=0.0) and fused (beta=0.25)
                res_pure = evaluate_cascade_records(
                    archive_records, s2_preds, schema=schema, train_class_counts=train_class_counts, alpha=0.5, beta=0.0
                )
                res_fused = evaluate_cascade_records(
                    archive_records, s2_preds, schema=schema, train_class_counts=train_class_counts, alpha=0.5, beta=0.25
                )
                score = max(res_pure["exact_1283"]["mAP50-95"], res_fused["exact_1283"]["mAP50-95"])
                is_best = score > best_metric
                if is_best:
                    best_metric = score
                    torch.save(ckpt_payload, args.out / "best_stage2.pt")

                metrics = {"epoch": epoch, "pure": res_pure, "fused": res_fused}
                results = [("Pure-S2", res_pure, False), ("Fused-S1+S2", res_fused, is_best)]
                if args.score_deployment:
                    deploy = evaluate_cascade_records(
                        archive_records, s2_preds, schema=schema, train_class_counts=train_class_counts,
                        **DEPLOYMENT_SCORING,
                    )
                    metrics.update(deployment=deploy, deployment_scoring=DEPLOYMENT_SCORING)
                    deploy_score = deploy["exact_1283"]["mAP50-95"]
                    improved = deploy_score > best_deployment
                    if improved:
                        best_deployment = deploy_score
                        torch.save(ckpt_payload, args.out / "best_deployment_stage2.pt")
                    improved50 = deploy["exact_1283"]["mAP50"] > best_exact50
                    if improved50:
                        best_exact50 = deploy["exact_1283"]["mAP50"]
                        torch.save(ckpt_payload, args.out / "best_exact50_stage2.pt")
                    results.append(("Deployment AP50", deploy, improved50))
                if cycles is not None:
                    metrics["cumulative_unique_boxes"] = cycles.unique_boxes
                for label, r, improved in results:
                    tag = " ★ NEW BEST" if improved else ""
                    ex, sp, at = r["exact_1283"], r["species_431"], r["attributes_at_025"]
                    bk = ex["buckets"]
                    print(
                        f"  [VAL S2 Ep{epoch:02d} {label}] Exact: mAP50={ex['mAP50']:.4f} mAP95={ex['mAP50-95']:.4f} "
                        f"wAP50={ex['wAP50']:.4f} | Species: sp50={sp['mAP50']:.4f} sp95={sp['mAP50-95']:.4f} "
                        f"sp_w50={sp['wAP50']:.4f} | Attr: G={at['gender_acc']} A={at['age_acc']} | "
                        f"m10={bk['main_ge10']['mAP50-95']:.4f} rare={bk['rare_10_19']['mAP50-95']:.4f} "
                        f"tail={bk['tail_lt10']['mAP50-95']:.4f}{tag} ({time.time()-ev_t0:.0f}s)",
                        flush=True,
                    )
                with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
