#!/usr/bin/env python3
"""Shared crop extraction, geometry metadata, and Stage-1 proposal utilities for Pbiomon cascade."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
META_DIM = 5


def is_night_ir_bgr(img_bgr: np.ndarray, tol: float = 4.0) -> float:
    """Return 1.0 when an image is effectively grayscale/infrared, else 0.0."""
    if img_bgr.ndim == 2 or img_bgr.shape[2] == 1:
        return 1.0
    # Subsample for speed
    small = img_bgr[::8, ::8]
    if small.size == 0:
        small = img_bgr
    b, g, r = small[:, :, 0].astype(np.int16), small[:, :, 1].astype(np.int16), small[:, :, 2].astype(np.int16)
    diff = (np.abs(b - g).mean() + np.abs(g - r).mean()) * 0.5
    return 1.0 if float(diff) <= tol else 0.0


def compute_box_meta(
    xyxy: tuple[float, float, float, float] | np.ndarray,
    img_w: int,
    img_h: int,
    is_ir: float,
) -> np.ndarray:
    """Compute normalized 5-d geometric + IR-modality prior vector for a detection box."""
    x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
    w_img = max(float(img_w), 1.0)
    h_img = max(float(img_h), 1.0)
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    w_rel = min(max(bw / w_img, 1e-4), 1.0)
    h_rel = min(max(bh / h_img, 1e-4), 1.0)
    log_aspect = float(np.clip(math.log(bw / bh), -3.0, 3.0)) / 3.0
    y_center = min(max(0.5 * (y1 + y2) / h_img, 0.0), 1.0)
    return np.array([w_rel, h_rel, log_aspect, y_center, float(is_ir)], dtype=np.float32)


def extract_square_crop(
    img_bgr: np.ndarray,
    xyxy: tuple[float, float, float, float] | np.ndarray,
    *,
    context_margin: float = 0.12,
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    out_size: int = 224,
    is_ir: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop an RGB square-padded patch with context margin and return (rgb_uint8, meta_5d)."""
    h_img, w_img = img_bgr.shape[:2]
    if is_ir is None:
        is_ir = is_night_ir_bgr(img_bgr)
    meta = compute_box_meta(xyxy, w_img, h_img, is_ir)

    x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
    bw = max(x2 - x1, 2.0)
    bh = max(y2 - y1, 2.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    if jitter > 0.0 and rng is not None:
        cx += float(rng.uniform(-jitter, jitter)) * bw
        cy += float(rng.uniform(-jitter, jitter)) * bh
        bw *= 1.0 + float(rng.uniform(-jitter, jitter))
        bh *= 1.0 + float(rng.uniform(-jitter, jitter))

    bw *= 1.0 + 2.0 * context_margin
    bh *= 1.0 + 2.0 * context_margin

    # Square crop side length preserves aspect ratio without squashing deer antlers / body shapes
    side = max(bw, bh, 4.0)
    half = 0.5 * side
    sx1 = int(math.floor(cx - half))
    sy1 = int(math.floor(cy - half))
    sx2 = int(math.ceil(cx + half))
    sy2 = int(math.ceil(cy + half))

    # Clamp to image and pad overflow with mean border color
    ix1, iy1 = max(0, sx1), max(0, sy1)
    ix2, iy2 = min(w_img, sx2), min(h_img, sy2)
    if ix2 <= ix1 or iy2 <= iy1:
        ix1, iy1, ix2, iy2 = 0, 0, w_img, h_img

    patch = img_bgr[iy1:iy2, ix1:ix2]
    pad_l = max(0, ix1 - sx1)
    pad_t = max(0, iy1 - sy1)
    pad_r = max(0, sx2 - ix2)
    pad_b = max(0, sy2 - iy2)

    if pad_l or pad_t or pad_r or pad_b:
        mean_val = tuple(int(round(v)) for v in patch.mean(axis=(0, 1))) if patch.size else (114, 114, 114)
        patch = cv2.copyMakeBorder(
            patch, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=mean_val
        )

    interp = cv2.INTER_AREA if min(patch.shape[:2]) > out_size else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb, meta


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = boxes_a.astype(np.float32)
    b = boxes_b.astype(np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def yolo_label_to_xyxy(line: str, img_w: int, img_h: int) -> tuple[int, tuple[float, float, float, float]] | None:
    """Parse one YOLO normalized label line `cls xc yc w h` into (cls_id, (x1, y1, x2, y2))."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    xc, yc, w, h = (float(parts[1]) * img_w, float(parts[2]) * img_h, float(parts[3]) * img_w, float(parts[4]) * img_h)
    x1 = max(0.0, xc - 0.5 * w)
    y1 = max(0.0, yc - 0.5 * h)
    x2 = min(float(img_w), xc + 0.5 * w)
    y2 = min(float(img_h), yc + 0.5 * h)
    if x2 <= x1 or y2 <= y1:
        return None
    return cls_id, (x1, y1, x2, y2)


def label_path_for_image(image_path: Path) -> Path:
    """Resolve frozen YOLO label path corresponding to an image path."""
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
