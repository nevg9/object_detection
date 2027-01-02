#!/usr/bin/env python3
"""Stage-1 proposal extraction and Two-Stage Cascade Archive evaluation for Pbiomon.

Provides:
1. Multi-GPU Stage-1 proposal extraction (and train-split hard-negative mining).
2. Unified Two-Stage scoring, log-linear fusion, and confidence-gated routing.
3. Exact Archive 20,245 benchmark evaluation matching `pbiomon_train.py` / `pbiomon_attr_head.py`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import pbiomon_attr_head
from pbiomon_attr_head import build_attribute_schema
from pbiomon_crop_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    box_iou_matrix,
    extract_square_crop,
    is_night_ir_bgr,
    label_path_for_image,
    read_jsonl_gz,
    write_jsonl_gz,
    yolo_label_to_xyxy,
)
from pbiomon_stage2_model import Stage2CascadeClassifier, build_stage2_from_registry
from pbiomon_train import compute_bucket_metrics


IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)


def match_predictions_to_gt(
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS,
) -> np.ndarray:
    """Standard Ultralytics greedy IoU matching returning boolean TP matrix (N_pred, len(iou_thresholds))."""
    n_pred = len(pred_boxes)
    n_thr = len(iou_thresholds)
    tp = np.zeros((n_pred, n_thr), dtype=bool)
    if n_pred == 0 or len(gt_boxes) == 0:
        return tp

    ious = box_iou_matrix(gt_boxes, pred_boxes)  # (N_gt, N_pred)
    correct_cls = gt_cls[:, None] == pred_cls[None, :]
    for t_idx, thr in enumerate(iou_thresholds):
        matches = np.nonzero((ious >= float(thr)) & correct_cls)
        if len(matches[0]) == 0:
            continue
        pairs = np.stack([matches[0], matches[1], ious[matches]], axis=1)
        if len(pairs) > 1:
            pairs = pairs[pairs[:, 2].argsort()[::-1]]
            _, unique_p = np.unique(pairs[:, 1], return_index=True)
            pairs = pairs[unique_p]
            _, unique_g = np.unique(pairs[:, 0], return_index=True)
            pairs = pairs[unique_g]
        tp[pairs[:, 1].astype(np.int64), t_idx] = True
    return tp


def combine_stage1_stage2_box(
    det_conf: float,
    s1_sp_id: int,
    p_bg: float,
    p_species: np.ndarray,
    *,
    alpha: float = 0.5,
    beta: float = 0.0,
    species_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Combine Stage-1 objectness & optional species prior with Stage-2 foreground & species probs."""
    s_det = float(np.clip(det_conf, 1e-6, 1.0))
    s_fg = float(np.clip(1.0 - p_bg, 1e-6, 1.0))
    s_obj = (s_det ** float(alpha)) * (s_fg ** (1.0 - float(alpha)))

    p_sp = np.asarray(p_species, dtype=np.float64)
    p_sp = np.clip(p_sp, 1e-7, 1.0)
    if species_weights is not None:
        p_sp *= species_weights
    p_sp /= p_sp.sum()

    if beta > 0.0 and 0 <= int(s1_sp_id) < len(p_sp):
        # Smooth Stage-1 prior: concentrates probability mass on Stage-1 top species proportional to det_conf
        n_sp = len(p_sp)
        p1 = np.full(n_sp, (1.0 - s_det) / max(n_sp - 1, 1), dtype=np.float64)
        p1[int(s1_sp_id)] = s_det
        p1 = np.clip(p1, 1e-7, 1.0)
        fused = (p1 ** float(beta)) * (p_sp ** (1.0 - float(beta)))
        fused /= max(float(fused.sum()), 1e-12)
        p_sp = fused
    return float(s_obj), p_sp.astype(np.float32)


def species_prior_weights(schema, train_class_counts, power):
    """Use the same per-species counts as Stage-2 training, without changing BG or person."""
    if not np.isfinite(power) or not 0 <= power <= 1:
        raise ValueError("species_prior_power must be in [0, 1]")
    if power == 0:
        return None
    counts = pbiomon_attr_head.aggregate_species_train_counts(
        train_class_counts, schema["cls_to_sp"], schema["nc_sp"]
    )
    return np.array([max(counts[str(i)], 1) ** power for i in range(schema["nc_sp"])])


def compose_exact_scores(p_sp, p_g, p_a, valid, cls_to_sp, cls_to_ga, power=1.0, *,
                         head_logits=None, head_weight=0.):
    """Rank legal tuples. Non-unit powers give ranking scores, not calibrated probabilities."""
    ga = (p_g[:, None] * p_a[None, :]).reshape(12)
    if head_logits is not None:
        # Geometrically pool within each species only. This cannot alter species or routing scores.
        joint = (1. - head_weight) * np.log(np.maximum(ga[cls_to_ga], 1e-12)) + head_weight * head_logits
        peaks = np.full(len(p_sp), -np.inf, dtype=np.float32)
        np.maximum.at(peaks, cls_to_sp, joint)
        joint = np.exp(joint - peaks[cls_to_sp])
        conditional = joint / np.bincount(cls_to_sp, weights=joint, minlength=len(p_sp))[cls_to_sp]
        return p_sp[cls_to_sp] * conditional ** power
    # Explicit 12-term reduction avoids spurious floating point warnings from some BLAS kernels.
    denom = np.maximum(np.einsum("sk,k->s", valid, ga), 1e-6)
    if power == 1.0:
        return (p_sp / denom)[cls_to_sp] * ga[cls_to_ga]
    conditional = ga[cls_to_ga] / denom[cls_to_sp]
    return p_sp[cls_to_sp] * conditional ** power


def should_route_to_stage2(
    det_conf: float,
    s1_exact_conf: float,
    *,
    gate_conf: float | None = None,
) -> bool:
    """Return True if a Stage-1 proposal should be refined by Stage-2."""
    if gate_conf is None or gate_conf >= 1.0:
        return True
    return float(s1_exact_conf) < float(gate_conf)


def extract_stage1_proposals(
    weights_path: Path,
    image_list_path: Path,
    out_path: Path,
    *,
    registry: list[dict[str, Any]],
    frozen_dir: Path | None = None,
    imgsz: int = 640,
    conf: float = 0.05,
    nms_iou: float = 0.65,
    max_det: int = 40,
    batch_size: int = 32,
    device: str = "0",
    agnostic_nms: bool = True,
    max_images: int = 0,
    mine_hard_neg_iou: float | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> Path:
    """Run Stage-1 YOLO detector on an image list and save compact proposal records (JSONL.GZ)."""
    from PIL import ImageFile
    from ultralytics import YOLO

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    pbiomon_attr_head.install_attr_criterion_hook()
    schema = build_attribute_schema(registry)
    cls_to_sp = schema["cls_to_sp"]
    cls_to_g = schema["cls_to_g"]
    cls_to_a = schema["cls_to_a"]

    base_dir = frozen_dir if frozen_dir is not None else image_list_path.parent
    all_images = []
    for line in image_list_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        p = Path(s)
        all_images.append(p if p.is_absolute() else (base_dir / p))
    if max_images > 0:
        all_images = all_images[:max_images]
    shard = all_images[rank::world_size]

    model = YOLO(str(weights_path), task="detect")
    is_two_class_s1 = len(getattr(model, "names", {}) or {}) <= 3
    rows: list[dict[str, Any]] = []
    t0 = time.time()

    for start in range(0, len(shard), batch_size):
        chunk = shard[start : start + batch_size]
        valid_paths: list[Path] = []
        valid_bgrs: list[np.ndarray] = []
        for p in chunk:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                continue
            valid_paths.append(p)
            valid_bgrs.append(bgr)
        if not valid_paths:
            continue
        results = model.predict(
            source=valid_bgrs,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            half=torch.cuda.is_available(),
            device=device,
            verbose=False,
        )
        for img_path, res in zip(valid_paths, results):
            orig_h, orig_w = int(res.orig_shape[0]), int(res.orig_shape[1])
            boxes_obj = res.boxes
            proposals = []
            if boxes_obj is not None and len(boxes_obj) > 0:
                xyxy_arr = boxes_obj.xyxy.detach().cpu().numpy()
                conf_arr = boxes_obj.conf.detach().cpu().numpy()
                cls_arr = boxes_obj.cls.detach().cpu().numpy().astype(int)
                for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
                    cid = int(cid)
                    if is_two_class_s1:
                        # 2-class Stage-1 (0: animal, 1: person): emit animal boxes as class-agnostic proposals
                        if cid != 0:
                            continue
                        proposals.append({
                            "xyxy": [round(float(v), 2) for v in box.tolist()],
                            "conf": round(float(score), 5),
                            "exact_cls": -1,
                            "sp_id": -1,
                            "g_id": 0,
                            "a_id": 0,
                            "s1_cls": cid,
                        })
                    else:
                        if not (0 <= cid < len(cls_to_sp)):
                            continue
                        proposals.append({
                            "xyxy": [round(float(v), 2) for v in box.tolist()],
                            "conf": round(float(score), 5),
                            "exact_cls": cid,
                            "sp_id": int(cls_to_sp[cid]),
                            "g_id": int(cls_to_g[cid]),
                            "a_id": int(cls_to_a[cid]),
                        })

            # Parse GT labels from frozen labels/ directory
            lbl_path = label_path_for_image(img_path)
            gts = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parsed = yolo_label_to_xyxy(line, orig_w, orig_h)
                    if parsed is not None:
                        cid, gbox = parsed
                        gts.append({
                            "xyxy": [round(float(v), 2) for v in gbox],
                            "exact_cls": int(cid),
                            "sp_id": int(cls_to_sp[cid]),
                            "g_id": int(cls_to_g[cid]),
                            "a_id": int(cls_to_a[cid]),
                        })

            if mine_hard_neg_iou is not None:
                # Keep ONLY false-positive boxes whose max IoU against all GT boxes < mine_hard_neg_iou
                if proposals:
                    p_arr = np.array([p["xyxy"] for p in proposals], dtype=np.float32)
                    if gts:
                        g_arr = np.array([g["xyxy"] for g in gts], dtype=np.float32)
                        max_ious = box_iou_matrix(p_arr, g_arr).max(axis=1)
                    else:
                        max_ious = np.zeros(len(p_arr), dtype=np.float32)
                    hard_negs = [
                        p for p, iou_v in zip(proposals, max_ious) if float(iou_v) < float(mine_hard_neg_iou)
                    ]
                    if hard_negs:
                        rows.append({
                            "image": str(img_path),
                            "w": orig_w,
                            "h": orig_h,
                            "hard_negatives": hard_negs,
                        })
            else:
                rows.append({
                    "image": str(img_path),
                    "w": orig_w,
                    "h": orig_h,
                    "proposals": proposals,
                    "gts": gts,
                })

        if rank == 0 and ((start // batch_size) % 25 == 0 or start + batch_size >= len(shard)):
            done = min(start + batch_size, len(shard))
            rate = done / max(time.time() - t0, 1e-3)
            print(f"[extract rank={rank}] {done}/{len(shard)} imgs ({rate:.1f} img/s)", flush=True)

    target_path = out_path if world_size == 1 else out_path.with_name(f"{out_path.name}.rank{rank}")
    write_jsonl_gz(target_path, rows)
    return target_path


class _ProposalCropDataset(Dataset):
    """Loads full-res images once per proposal batch and yields standardized crops + 5-d meta."""

    def __init__(self, flat_items: list[tuple[int, int, str, list[float]]], out_size: int = 224, context_margin: float = 0.12):
        self.items = flat_items
        self.out_size = int(out_size)
        self.context_margin = float(context_margin)
        self._cache_path: str | None = None
        self._cache_img: np.ndarray | None = None
        self._cache_ir: float = 0.0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img_idx, prop_idx, img_path, xyxy = self.items[idx]
        if self._cache_path != img_path or self._cache_img is None:
            img = cv2.imread(img_path)
            if img is None:
                img = np.zeros((256, 256, 3), dtype=np.uint8)
            self._cache_path = img_path
            self._cache_img = img
            self._cache_ir = is_night_ir_bgr(img)
        rgb, meta = extract_square_crop(
            self._cache_img,
            xyxy,
            context_margin=self.context_margin,
            jitter=0.0,
            out_size=self.out_size,
            is_ir=self._cache_ir,
        )
        tensor = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.transpose(tensor, (2, 0, 1))
        return torch.from_numpy(tensor), torch.from_numpy(meta), img_idx, prop_idx


@torch.no_grad()
def infer_stage2_on_proposals(
    model: Stage2CascadeClassifier,
    proposal_records: list[dict[str, Any]],
    *,
    out_size: int = 224,
    context_margin: float = 0.12,
    batch_size: int = 128,
    workers: int = 4,
    device: torch.device,
    temp: float = 1.0,
) -> dict[tuple[int, int], tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Run Stage-2 classifier on all proposals, returning {(img_idx, prop_idx): (p_bg, p_sp, p_g, p_a)}."""
    flat_items: list[tuple[int, int, str, list[float]]] = []
    for img_idx, rec in enumerate(proposal_records):
        img_path = rec["image"]
        for prop_idx, prop in enumerate(rec.get("proposals") or []):
            flat_items.append((img_idx, prop_idx, img_path, prop["xyxy"]))

    if not flat_items:
        return {}

    ds = _ProposalCropDataset(flat_items, out_size=out_size, context_margin=context_margin)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"))

    model.eval()
    results: dict[tuple[int, int], tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
    use_amp = device.type == "cuda"

    for imgs, metas, img_idxs, prop_idxs in loader:
        imgs = imgs.to(device, non_blocking=True)
        metas = metas.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model.predict_probs(imgs, metas, temp=temp)
        p_non_animal = out["p_bg"] + out.get("p_person", 0.0)
        p_bg = p_non_animal.clamp(0.0, 1.0).cpu().numpy()
        p_sp = out["p_species"].cpu().numpy()
        p_g = out["p_gender"].cpu().numpy()
        p_a = out["p_age"].cpu().numpy()
        for b in range(len(p_bg)):
            key = (int(img_idxs[b]), int(prop_idxs[b]))
            results[key] = (float(p_bg[b]), p_sp[b], p_g[b], p_a[b])
    return results


def detector_metrics(records, threshold=0.20):
    """Ignore category labels and use the joint evaluator's matching, sorting and AP integration."""
    from ultralytics.utils.metrics import ap_per_class

    matches, scores = [], []
    targets = 0
    for rec in records:
        props, gts = rec["proposals"], rec["gts"]
        targets += len(gts)
        if not props:
            continue
        conf = [p["conf"] for p in props]
        order = np.argsort(conf)[::-1]
        boxes = np.asarray([p["xyxy"] for p in props], dtype=np.float32)[order]
        gt_boxes = np.asarray([gt["xyxy"] for gt in gts], dtype=np.float32).reshape(-1, 4)
        matches.append(match_predictions_to_gt(boxes, np.zeros(len(boxes)), gt_boxes, np.zeros(len(gts))))
        scores.append(np.asarray(conf, dtype=np.float32)[order])
    tp = np.concatenate(matches) if matches else np.empty((0, len(IOU_THRESHOLDS)), dtype=bool)
    confidence = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
    if targets and len(confidence):
        ap = ap_per_class(tp, confidence, np.zeros(len(tp)), np.zeros(targets), plot=False)[5][0]
    else:
        ap = np.zeros(len(IOU_THRESHOLDS))
    keep = confidence >= threshold
    count = int(keep.sum())
    matched = int(tp[keep, 0].sum())
    return dict(targets=targets, proposals=len(confidence), ap50=float(ap[0]), ap75=float(ap[5]),
                ap50_95=float(ap.mean()), confidence=threshold, kept=count, matched50=matched,
                precision50=matched / max(count, 1), recall50=matched / max(targets, 1))


def _diagnose_animal_boxes(records, predictions, schema):
    """Measure AP without class splits, then audit one top-ranked tuple per matched box.

    Pair once in detector confidence order at IoU 0.5, ignoring the class.
    Unlike Attr@0.25, both predicted and annotated unknowns count here.
    """
    from pbiomon_train_stage1_v2 import _match_ap_per_class

    counts = dict(targets=0, matched=0, wrong_species=0, gender_only=0, age_only=0,
                  both_attributes=0, exact=0, unknown_to_known_gender=0, known_to_unknown_gender=0)
    # The denominator includes detector misses and wrong species. This prevents
    # aggressive rejection of difficult cases from inflating recall.
    slices = {}

    def groups(rec, gt):
        yield f"gender_{gt['g_id']}"
        yield f"age_{gt['a_id']}"
        if rec.get("origin"):
            yield rec["origin"]

    detector, fused = [], []
    for rec, scores in zip(records, predictions, strict=True):
        props, gt = rec["proposals"], rec["gts"]
        boxes = [{"xyxy": t["xyxy"], "cls": 0} for t in gt]
        det, obj = [], []
        for prop, (score, cid) in zip(props, scores, strict=True):
            if not 0 <= cid < schema["nc"]:
                raise ValueError("Box diagnostics require a complete label prediction for every proposal")
            det.append(dict(xyxy=prop["xyxy"], cls=0, conf=prop["conf"]))
            obj.append(dict(xyxy=prop["xyxy"], cls=0, conf=score))
        detector.append(dict(gts=boxes, preds=det))
        fused.append(dict(gts=boxes, preds=obj))
        counts["targets"] += len(gt)
        for target in gt:
            for name in groups(rec, target):
                slices.setdefault(name, {"targets": 0, "correct": 0})["targets"] += 1
        if not props or not gt:
            continue
        ious = box_iou_matrix(np.array([t["xyxy"] for t in gt], dtype=np.float32),
                              np.array([p["xyxy"] for p in props], dtype=np.float32))
        seen = set()
        for j in sorted(range(len(props)), key=lambda j: -props[j]["conf"]):
            k = int(ious[:, j].argmax())
            if ious[k, j] < 0.5 or k in seen:
                continue
            seen.add(k)
            counts["matched"] += 1
            cid, target = scores[j][1], gt[k]
            if schema["cls_to_sp"][cid] != target["sp_id"]:
                counts["wrong_species"] += 1
                continue
            gender = schema["cls_to_g"][cid]
            wrong_g = gender != target["g_id"]
            wrong_a = schema["cls_to_a"][cid] != target["a_id"]
            for name, correct in zip(groups(rec, target), (not wrong_g, not wrong_a, not (wrong_g or wrong_a))):
                slices[name]["correct"] += int(correct)
            if wrong_g:
                counts["unknown_to_known_gender"] += int(target["g_id"] == 0)
                counts["known_to_unknown_gender"] += int(gender == 0)
                counts["both_attributes" if wrong_a else "gender_only"] += 1
            else:
                counts["age_only" if wrong_a else "exact"] += 1
    for item in slices.values():
        item["recall"] = item["correct"] / item["targets"]
    iou50 = IOU_THRESHOLDS[:1]
    return {
        "detector_joint_metrics": detector_metrics(records),
        "detector_ap50": _match_ap_per_class(detector, 0, iou50)["ap50"],
        "fused_objectness_ap50": _match_ap_per_class(fused, 0, iou50)["ap50"],
        "top1_at_iou50": counts,
        "recall_at_iou50": slices,
    }


def evaluate_cascade_records(
    proposal_records: list[dict[str, Any]],
    stage2_preds: dict[tuple[int, int], tuple[float, np.ndarray, np.ndarray, np.ndarray]] | None,
    *,
    schema: dict[str, Any],
    train_class_counts: dict[str, int],
    alpha: float = 0.5,
    beta: float = 0.0,
    gate_conf: float | None = None,
    top_k_exact: int = 12,
    top_k_species: int = 5,
    min_score: float = 0.001,
    attr_conf_thr: float = 0.25,
    species_prior_power: float = 0.0,
    attribute_score_power: float = 1.0,
    box_diagnostics: bool = False,
    class_diagnostics: bool = False,
    head_logits: dict[tuple[int, int], np.ndarray] | None = None,
    head_weight: float = 0.,
) -> dict[str, Any]:
    """Compute Archive Exact-1283, Species-431, Buckets, and Attr@0.25 metrics on proposal records.

    When `stage2_preds is None`, evaluates Stage-1 proposals alone (sanity check baseline).
    """
    from ultralytics.utils.metrics import ap_per_class

    nc = int(schema["nc"])
    nc_sp = int(schema["nc_sp"])
    cls_to_sp = np.asarray(schema["cls_to_sp"], dtype=np.int64)
    cls_to_g = np.asarray(schema["cls_to_g"], dtype=np.int64)
    cls_to_a = np.asarray(schema["cls_to_a"], dtype=np.int64)
    cls_to_ga = cls_to_g * 4 + cls_to_a
    sp_valid_ga = np.zeros((nc_sp, 12), dtype=np.float32)
    sp_valid_ga[cls_to_sp, cls_to_ga] = 1.0
    weights = species_prior_weights(schema, train_class_counts, species_prior_power)
    if not np.isfinite(attribute_score_power) or attribute_score_power <= 0:
        raise ValueError("attribute_score_power must be positive and finite")
    if not 0 <= head_weight <= 1 or (head_logits is None) != (head_weight == 0):
        raise ValueError("Expected paired head logits and a weight in (0, 1]")

    ex_tp_list, ex_conf_list, ex_pcls_list, ex_tcls_list = [], [], [], []
    sp_tp_list, sp_conf_list, sp_pcls_list, sp_tcls_list = [], [], [], []
    g_correct = g_labeled = a_correct = a_labeled = 0
    total_props = routed_props = 0
    diagnostic_rows = []
    coverage = np.zeros((3, nc), dtype=np.int64) if class_diagnostics else None

    for img_idx, rec in enumerate(proposal_records):
        gts = rec.get("gts") or []
        gt_boxes = np.array([g["xyxy"] for g in gts], dtype=np.float32) if gts else np.zeros((0, 4), dtype=np.float32)
        gt_ex = np.array([g["exact_cls"] for g in gts], dtype=np.int64) if gts else np.zeros((0,), dtype=np.int64)
        gt_sp = np.array([g["sp_id"] for g in gts], dtype=np.int64) if gts else np.zeros((0,), dtype=np.int64)
        gt_g = np.array([g["g_id"] for g in gts], dtype=np.int64) if gts else np.zeros((0,), dtype=np.int64)
        gt_a = np.array([g["a_id"] for g in gts], dtype=np.int64) if gts else np.zeros((0,), dtype=np.int64)

        ex_boxes, ex_scores, ex_cids = [], [], []
        sp_boxes, sp_scores, sp_cids = [], [], []
        top1_boxes, top1_scores, top1_sp, top1_g, top1_a = [], [], [], [], []
        if box_diagnostics:
            diagnostic_rows.append([])

        for prop_idx, prop in enumerate(rec.get("proposals") or []):
            total_props += 1
            xyxy = prop["xyxy"]
            det_conf = float(prop["conf"])
            s1_ex = int(prop["exact_cls"])
            s1_sp = int(prop["sp_id"])
            s1_g = int(prop["g_id"])
            s1_a = int(prop["a_id"])

            use_s2 = (
                stage2_preds is not None
                and (img_idx, prop_idx) in stage2_preds
                and (s1_sp < 0 or should_route_to_stage2(det_conf, det_conf, gate_conf=gate_conf))
            )
            if use_s2:
                routed_props += 1
                p_bg, p_sp_raw, p_g, p_a = stage2_preds[(img_idx, prop_idx)]
                s_obj, p_sp = combine_stage1_stage2_box(
                    det_conf, s1_sp, p_bg, p_sp_raw, alpha=alpha, beta=beta, species_weights=weights
                )

                # Species top-K emissions
                sp_score_vec = s_obj * p_sp
                k_sp = min(top_k_species, len(sp_score_vec))
                top_sp_idx = np.argpartition(sp_score_vec, -k_sp)[-k_sp:]
                top_sp_idx = top_sp_idx[np.argsort(sp_score_vec[top_sp_idx])[::-1]]
                for sid in top_sp_idx:
                    sc = float(sp_score_vec[sid])
                    if sc >= min_score:
                        sp_boxes.append(xyxy)
                        sp_scores.append(sc)
                        sp_cids.append(int(sid))

                # Exact-1283 composition
                ex_score_vec = s_obj * compose_exact_scores(
                    p_sp, p_g, p_a, sp_valid_ga, cls_to_sp, cls_to_ga, attribute_score_power,
                    head_logits=None if head_logits is None else head_logits[img_idx, prop_idx],
                    head_weight=head_weight,
                )
                k_ex = min(top_k_exact, len(ex_score_vec))
                top_ex_idx = np.argpartition(ex_score_vec, -k_ex)[-k_ex:]
                top_ex_idx = top_ex_idx[np.argsort(ex_score_vec[top_ex_idx])[::-1]]
                if box_diagnostics:
                    diagnostic_rows[-1].append((s_obj, int(top_ex_idx[0])))
                for eid in top_ex_idx:
                    sc = float(ex_score_vec[eid])
                    if sc >= min_score:
                        ex_boxes.append(xyxy)
                        ex_scores.append(sc)
                        ex_cids.append(int(eid))

                # Top-1 box summary for Attr@0.25
                best_sp = int(top_sp_idx[0])
                best_sp_sc = float(sp_score_vec[best_sp])
                best_g = int(np.argmax(p_g[1:3]) + 1)
                best_a = int(np.argmax(p_a[1:4]) + 1)
                top1_boxes.append(xyxy)
                top1_scores.append(best_sp_sc)
                top1_sp.append(best_sp)
                top1_g.append(best_g)
                top1_a.append(best_a)
            else:
                if box_diagnostics:
                    diagnostic_rows[-1].append((det_conf, s1_ex))
                if det_conf >= min_score:
                    ex_boxes.append(xyxy)
                    ex_scores.append(det_conf)
                    ex_cids.append(s1_ex)
                    sp_boxes.append(xyxy)
                    sp_scores.append(det_conf)
                    sp_cids.append(s1_sp)
                    top1_boxes.append(xyxy)
                    top1_scores.append(det_conf)
                    top1_sp.append(s1_sp)
                    top1_g.append(s1_g)
                    top1_a.append(s1_a)

        # Sort descending by confidence before matching (matching Ultralytics)
        if ex_boxes:
            order = np.argsort(ex_scores)[::-1]
            eb = np.asarray(ex_boxes, dtype=np.float32)[order]
            es = np.asarray(ex_scores, dtype=np.float32)[order]
            ec = np.asarray(ex_cids, dtype=np.int64)[order]
            etp = match_predictions_to_gt(eb, ec, gt_boxes, gt_ex)
        else:
            etp = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
            es = np.zeros((0,), dtype=np.float32)
            ec = np.zeros((0,), dtype=np.int64)
        ex_tp_list.append(etp)
        ex_conf_list.append(es)
        ex_pcls_list.append(ec)
        ex_tcls_list.append(gt_ex)

        if class_diagnostics and len(gt_ex):
            # Existence of a covering candidate, before the one-to-one TP assignment.
            props = np.asarray([p["xyxy"] for p in rec.get("proposals") or []], dtype=np.float32)
            if len(props):
                hit = (box_iou_matrix(gt_boxes, props) >= .5).any(axis=1)
                np.add.at(coverage[0], gt_ex[hit], 1)
            if len(ec):
                overlaps = box_iou_matrix(gt_boxes, eb) >= .5
                species = (overlaps & (gt_sp[:, None] == cls_to_sp[ec])).any(axis=1)
                exact = (overlaps & (gt_ex[:, None] == ec)).any(axis=1)
                np.add.at(coverage[1], gt_ex[species], 1)
                np.add.at(coverage[2], gt_ex[exact], 1)

        if sp_boxes:
            order = np.argsort(sp_scores)[::-1]
            sb = np.asarray(sp_boxes, dtype=np.float32)[order]
            ss = np.asarray(sp_scores, dtype=np.float32)[order]
            sc_arr = np.asarray(sp_cids, dtype=np.int64)[order]
            stp = match_predictions_to_gt(sb, sc_arr, gt_boxes, gt_sp)
        else:
            stp = np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
            ss = np.zeros((0,), dtype=np.float32)
            sc_arr = np.zeros((0,), dtype=np.int64)
        sp_tp_list.append(stp)
        sp_conf_list.append(ss)
        sp_pcls_list.append(sc_arr)
        sp_tcls_list.append(gt_sp)

        # Attr@0.25 accuracy on matched IoU>=0.50 species-correct boxes
        if top1_boxes and len(gt_boxes) > 0:
            tb = np.asarray(top1_boxes, dtype=np.float32)
            ts = np.asarray(top1_scores, dtype=np.float32)
            keep = ts >= float(attr_conf_thr)
            if keep.any():
                tb = tb[keep]
                tsp = np.asarray(top1_sp, dtype=np.int64)[keep]
                tg = np.asarray(top1_g, dtype=np.int64)[keep]
                ta = np.asarray(top1_a, dtype=np.int64)[keep]
                ious = box_iou_matrix(gt_boxes, tb)
                for gi in range(len(gt_boxes)):
                    row_ious = ious[gi]
                    best_pi = int(np.argmax(row_ious))
                    if float(row_ious[best_pi]) >= 0.50 and int(tsp[best_pi]) == int(gt_sp[gi]):
                        if gt_g[gi] > 0:
                            g_labeled += 1
                            g_correct += int(tg[best_pi] == gt_g[gi])
                        if gt_a[gi] > 0:
                            a_labeled += 1
                            a_correct += int(ta[best_pi] == gt_a[gi])

    # Aggregate AP metrics
    ex_tp = np.concatenate(ex_tp_list, axis=0)
    ex_conf = np.concatenate(ex_conf_list, axis=0)
    ex_pcls = np.concatenate(ex_pcls_list, axis=0)
    ex_tcls = np.concatenate(ex_tcls_list, axis=0)
    ex_res = ap_per_class(ex_tp, ex_conf, ex_pcls, ex_tcls, plot=False)
    p_c, r_c, ap_mat, ap_idx = ex_res[2], ex_res[3], ex_res[5], ex_res[6]
    ap50_c, ap_c = ap_mat[:, 0], ap_mat.mean(1)
    nt_per_class = np.bincount(ex_tcls.astype(int), minlength=max(int(ex_tcls.max()) + 1 if len(ex_tcls) else 0, nc))
    buckets = compute_bucket_metrics(ap_idx, ap50_c, ap_c, p_c, r_c, nt_per_class, train_class_counts)

    sp_tp = np.concatenate(sp_tp_list, axis=0)
    sp_conf = np.concatenate(sp_conf_list, axis=0)
    sp_pcls = np.concatenate(sp_pcls_list, axis=0)
    sp_tcls = np.concatenate(sp_tcls_list, axis=0)
    sp_res = ap_per_class(sp_tp, sp_conf, sp_pcls, sp_tcls, plot=False)
    sp_p, sp_r, sp_ap_mat, sp_idx = sp_res[2], sp_res[3], sp_res[5], sp_res[6]
    sp_ap50, sp_ap = sp_ap_mat[:, 0], sp_ap_mat.mean(1)
    sp_nt = np.bincount(sp_tcls.astype(int), minlength=max(int(sp_tcls.max()) + 1 if len(sp_tcls) else 0, nc_sp))
    sp_weights = np.array([sp_nt[int(c)] for c in sp_idx], dtype=np.float64)
    wsum = max(float(sp_weights.sum()), 1.0)

    report = {
        "images": len(proposal_records),
        "total_proposals": int(total_props),
        "routed_to_stage2": int(routed_props),
        "routed_fraction": round(routed_props / max(total_props, 1), 4),
        "alpha": float(alpha),
        "beta": float(beta),
        "gate_conf": gate_conf,
        "exact_1283": {
            "targets": int(len(ex_tcls)),
            "classes": int(len(ap_idx)),
            "precision": round(float(p_c.mean()), 6),
            "recall": round(float(r_c.mean()), 6),
            "mAP50": round(float(ap50_c.mean()), 6),
            "mAP50-95": round(float(ap_c.mean()), 6),
            "wAP50": (buckets.get("weighted") or {}).get("mAP50"),
            "wAP50-95": (buckets.get("weighted") or {}).get("mAP50-95"),
            "buckets": buckets,
        },
        "species_431": {
            "targets": int(len(sp_tcls)),
            "classes": int(len(sp_idx)),
            "precision": round(float(sp_p.mean()), 6),
            "recall": round(float(sp_r.mean()), 6),
            "mAP50": round(float(sp_ap50.mean()), 6),
            "mAP50-95": round(float(sp_ap.mean()), 6),
            "wAP50": round(float((sp_ap50 * sp_weights).sum() / wsum), 6),
            "wAP50-95": round(float((sp_ap * sp_weights).sum() / wsum), 6),
        },
        "attributes_at_025": {
            "gender_correct": int(g_correct),
            "gender_labeled": int(g_labeled),
            "gender_acc": round(g_correct / g_labeled, 6) if g_labeled else None,
            "age_correct": int(a_correct),
            "age_labeled": int(a_labeled),
            "age_acc": round(a_correct / a_labeled, 6) if a_labeled else None,
        },
    }
    if box_diagnostics:
        report["animal_boxes"] = _diagnose_animal_boxes(proposal_records, diagnostic_rows, schema)
    if class_diagnostics:
        if stage2_preds is None or routed_props != total_props or (ex_pcls < 0).any():
            raise ValueError("Per-class diagnostics require full Stage-2 predictions")
        emitted = np.bincount(ex_pcls, minlength=nc)
        matched = np.bincount(ex_pcls[ex_tp[:, 0]], minlength=nc)
        report["exact_per_class"] = [
            dict(id=int(c), train_images=int(train_class_counts.get(str(c), 0)),
                 targets=int(nt_per_class[c]), covered=int(coverage[0, c]),
                 species_emitted=int(coverage[1, c]), exact_emitted=int(coverage[2, c]),
                 predictions=int(emitted[c]), matched50=int(matched[c]), ap50=float(ap))
            for c, ap in zip(ap_idx, ap50_c)
        ]
    return report


def _merge_shards(out_path: Path, world_size: int) -> None:
    merged = []
    for r in range(world_size):
        shard_path = out_path.with_name(f"{out_path.name}.rank{r}")
        if shard_path.is_file():
            merged.extend(read_jsonl_gz(shard_path))
            shard_path.unlink()
    write_jsonl_gz(out_path, merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-proposals", help="Run Stage-1 YOLO to extract Archive proposals or train hard negatives")
    p_ext.add_argument("--weights", type=Path, required=True)
    p_ext.add_argument("--frozen", type=Path, required=True)
    p_ext.add_argument("--image-list", type=Path, required=True)
    p_ext.add_argument("--out", type=Path, required=True)
    p_ext.add_argument("--imgsz", type=int, default=640)
    p_ext.add_argument("--conf", type=float, default=0.05)
    p_ext.add_argument("--nms-iou", type=float, default=0.65)
    p_ext.add_argument("--max-det", type=int, default=40)
    p_ext.add_argument("--batch", type=int, default=32)
    p_ext.add_argument("--max-images", type=int, default=0)
    p_ext.add_argument("--mine-hard-neg-iou", type=float, default=None)
    p_ext.add_argument("--class-aware-nms", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate Stage-1 + Stage-2 cascade on Archive proposals")
    p_eval.add_argument("--frozen", type=Path, required=True)
    p_eval.add_argument("--proposals", type=Path, required=True)
    p_eval.add_argument("--stage2-ckpt", type=Path, default=None)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--batch", type=int, default=128)
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument("--grid-search", action="store_true")
    p_eval.add_argument("--alpha", type=float, default=0.5)
    p_eval.add_argument("--beta", type=float, default=0.0)
    p_eval.add_argument("--gate-conf", type=float, default=None)
    p_eval.add_argument("--temp", type=float, default=1.0)
    p_eval.add_argument("--species-prior-power", type=float, default=0.0,
                        help="Exponent for training species frequencies applied before renormalization")
    p_eval.add_argument("--attribute-score-power", type=float, default=1.0,
                        help="Exponent on the conditional attribute score for Exact ranking only")
    p_eval.add_argument("--cache-dir", type=str, default=None)

    args = parser.parse_args()
    if args.cmd == "evaluate" and (
        args.species_prior_power != 0 or args.attribute_score_power != 1
    ) and args.stage2_ckpt is None:
        parser.error("Stage-2 scoring options require --stage2-ckpt")
    registry = json.loads((args.frozen / "classes.json").read_bytes())

    if args.cmd == "extract-proposals":
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = str(local_rank) if torch.cuda.is_available() else "cpu"
        if world_size > 1:
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        extract_stage1_proposals(
            args.weights,
            args.image_list,
            args.out,
            registry=registry,
            frozen_dir=args.frozen,
            imgsz=args.imgsz,
            conf=args.conf,
            nms_iou=args.nms_iou,
            max_det=args.max_det,
            batch_size=args.batch,
            device=device,
            agnostic_nms=not args.class_aware_nms,
            max_images=args.max_images,
            mine_hard_neg_iou=args.mine_hard_neg_iou,
            rank=rank,
            world_size=world_size,
        )
        if world_size > 1:
            torch.distributed.barrier()
            if rank == 0:
                _merge_shards(args.out, world_size)
                print(f"[extract] Merged {world_size} shards -> {args.out}", flush=True)
            torch.distributed.destroy_process_group()
        return

    if args.cmd == "evaluate":
        schema = build_attribute_schema(registry)
        train_counts = json.loads((args.frozen / "class-counts.json").read_bytes())["train"]["images"]
        records = read_jsonl_gz(args.proposals)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        report: dict[str, Any] = {}
        has_s1_species = any(
            int(p.get("sp_id", -1)) >= 0
            for r in records
            for p in (r.get("proposals") or [])
        )
        if has_s1_species:
            report["stage1_only"] = evaluate_cascade_records(
                records, None, schema=schema, train_class_counts=train_counts
            )
            print(
                f"[Stage-1 Only] Exact mAP50={report['stage1_only']['exact_1283']['mAP50']:.4f} "
                f"mAP95={report['stage1_only']['exact_1283']['mAP50-95']:.4f} "
                f"sp_mAP50={report['stage1_only']['species_431']['mAP50']:.4f} "
                f"G={report['stage1_only']['attributes_at_025']['gender_acc']} "
                f"A={report['stage1_only']['attributes_at_025']['age_acc']}",
                flush=True,
            )
        else:
            n_props = sum(len(r.get("proposals") or []) for r in records)
            report["stage1_only"] = {"class_agnostic_stage1": True, "images": len(records), "total_proposals": n_props}
            print(
                f"[Stage-1 Only] Class-agnostic 2-class Stage-1 ({len(records)} imgs, {n_props} proposals); "
                f"skipping 1283-class Stage-1-only baseline.",
                flush=True,
            )

        if args.stage2_ckpt is not None:
            ckpt = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {})
            model = build_stage2_from_registry(
                registry,
                backbone_name=cfg.get("backbone", "dinov2-reg-base"),
                pretrained=False,
                cache_dir=args.cache_dir,
                embed_dim=int(cfg.get("embed_dim", 512)),
                sp_emb_dim=int(cfg.get("sp_emb_dim", 64)),
                dropout=0.0,
                num_extra_classes=int(cfg.get("num_extra_classes", 1)),
            )
            sd = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
            model.load_state_dict(sd, strict=True)
            model.to(device)
            scoring = dict(species_prior_power=args.species_prior_power, attribute_score_power=args.attribute_score_power)
            report["scoring"] = {**scoring, "temperature": args.temp,
                                 "stage2_ckpt": str(args.stage2_ckpt), "proposals": str(args.proposals)}
            s2_preds = infer_stage2_on_proposals(
                model,
                records,
                out_size=int(cfg.get("imgsz", 224)),
                context_margin=float(cfg.get("context_margin", 0.12)),
                batch_size=args.batch,
                workers=args.workers,
                device=device,
                temp=args.temp,
            )
            if args.grid_search:
                grid = []
                beta_grid = (0.0, 0.2, 0.35) if has_s1_species else (0.0,)
                for alpha in (0.3, 0.5, 0.7):
                    for beta in beta_grid:
                        res = evaluate_cascade_records(
                            records, s2_preds, schema=schema, train_class_counts=train_counts, alpha=alpha, beta=beta,
                            **scoring,
                        )
                        grid.append(res)
                        print(
                            f"[Cascade a={alpha:.1f} b={beta:.2f}] Exact mAP50={res['exact_1283']['mAP50']:.4f} "
                            f"mAP95={res['exact_1283']['mAP50-95']:.4f} wAP50={res['exact_1283']['wAP50']:.4f} "
                            f"sp_mAP50={res['species_431']['mAP50']:.4f} "
                            f"G={res['attributes_at_025']['gender_acc']} A={res['attributes_at_025']['age_acc']}",
                            flush=True,
                        )
                best = max(grid, key=lambda r: r["exact_1283"]["mAP50-95"])
                report["best_cascade"] = best
                report["grid"] = grid

                if has_s1_species:
                    gating = []
                    for g_thr in (0.60, 0.75, 0.85, 0.90):
                        gres = evaluate_cascade_records(
                            records,
                            s2_preds,
                            schema=schema,
                            train_class_counts=train_counts,
                            alpha=best["alpha"],
                            beta=best["beta"],
                            gate_conf=g_thr,
                            **scoring,
                        )
                        gating.append(gres)
                        print(
                            f"[Gate<{g_thr:.2f} routed={gres['routed_fraction']*100:.1f}%] "
                            f"Exact mAP50={gres['exact_1283']['mAP50']:.4f} mAP95={gres['exact_1283']['mAP50-95']:.4f} "
                            f"sp_mAP50={gres['species_431']['mAP50']:.4f}",
                            flush=True,
                        )
                    report["gating_sweep"] = gating
            else:
                report["cascade"] = evaluate_cascade_records(
                    records,
                    s2_preds,
                    schema=schema,
                    train_class_counts=train_counts,
                    alpha=args.alpha,
                    beta=args.beta,
                    gate_conf=args.gate_conf,
                    **scoring,
                )

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved cascade evaluation report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
