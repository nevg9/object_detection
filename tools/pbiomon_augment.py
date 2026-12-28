#!/usr/bin/env python3
"""Pure OpenCV/NumPy camera-trap augmentations for wildlife detection (zero external deps).

Includes:
1. CameraTrapWatermarkMask: Masks top/bottom camera-trap timestamp/reserve watermark bands
   only when no ground-truth bounding box overlaps that band, preventing shortcut learning.
2. CameraTrapDegrade: Six lightweight pixel-level degradations tailored to day/night IR
   camera traps (ToGray, MotionBlur, GaussNoise, RandomGamma, CLAHE, ImageCompression)
   without altering bounding-box coordinates.
"""

from __future__ import annotations

import math
import random
from typing import Any

import cv2
import numpy as np


def _extract_gt_y_ranges_px(labels: dict[str, Any], height: int, width: int) -> list[tuple[float, float]]:
    """Return pixel-space (y1, y2) intervals for all ground-truth boxes in a YOLO labels dict."""
    instances = labels.get("instances")
    if instances is None:
        return []
    bboxes = getattr(instances, "bboxes", None)
    if bboxes is None or len(bboxes) == 0:
        return []
    arr = np.asarray(bboxes, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return []

    bbox_obj = getattr(instances, "_bboxes", None)
    fmt = getattr(bbox_obj, "format", "xyxy")
    normalized = bool(getattr(instances, "normalized", False))

    if fmt == "xywh":
        cy = arr[:, 1]
        bh = arr[:, 3]
        y1 = cy - bh * 0.5
        y2 = cy + bh * 0.5
    else:
        y1 = np.minimum(arr[:, 1], arr[:, 3])
        y2 = np.maximum(arr[:, 1], arr[:, 3])

    if normalized:
        y1 = y1 * float(height)
        y2 = y2 * float(height)
    return [(float(a), float(b)) for a, b in zip(y1, y2)]


class CameraTrapWatermarkMask:
    """Randomly mask top/bottom camera-trap watermark bands when clear of all GT boxes."""

    def __init__(self, margin_ratio: float = 0.08, p: float = 0.35):
        if not (0.0 < margin_ratio < 0.35):
            raise ValueError("margin_ratio must be in (0.0, 0.35)")
        self.margin_ratio = float(margin_ratio)
        self.p = float(p)

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        if self.p <= 0.0 or random.random() >= self.p:
            return labels
        img = labels.get("img")
        if img is None or img.ndim < 2 or img.shape[0] < 16:
            return labels
        h, w = img.shape[:2]
        band_h = max(1, int(round(h * self.margin_ratio)))
        if band_h * 2 >= h:
            return labels

        y_ranges = _extract_gt_y_ranges_px(labels, h, w)
        top_clear = all(y1 >= band_h for y1, _ in y_ranges)
        bot_clear = all(y2 <= (h - band_h) for _, y2 in y_ranges)
        if not (top_clear or bot_clear):
            return labels

        # Choose which clear bands to mask (at least one)
        if top_clear and bot_clear:
            choice = random.random()
            mask_top = choice < 0.70
            mask_bot = choice >= 0.30
        else:
            mask_top = top_clear
            mask_bot = bot_clear

        if random.random() < 0.5:
            fill_val: Any = 0
        else:
            mean_bgr = img.mean(axis=(0, 1))
            fill_val = np.round(mean_bgr).astype(img.dtype)

        if not img.flags.writeable:
            img = img.copy()
            labels["img"] = img
        if mask_top:
            img[:band_h, :] = fill_val
        if mask_bot:
            img[h - band_h :, :] = fill_val
        return labels


class CameraTrapDegrade:
    """Six lightweight pixel-level camera-trap degradations (box-invariant, zero external deps)."""

    def __init__(
        self,
        *,
        p_gray: float = 0.08,
        p_motion_blur: float = 0.05,
        p_gauss_noise: float = 0.06,
        p_gamma: float = 0.08,
        p_clahe: float = 0.03,
        p_jpeg: float = 0.05,
        gamma_range: tuple[float, float] = (0.75, 1.30),
        noise_sigma_range: tuple[float, float] = (3.0, 12.0),
        jpeg_quality_range: tuple[int, int] = (55, 95),
    ):
        self.p_gray = float(p_gray)
        self.p_motion_blur = float(p_motion_blur)
        self.p_gauss_noise = float(p_gauss_noise)
        self.p_gamma = float(p_gamma)
        self.p_clahe = float(p_clahe)
        self.p_jpeg = float(p_jpeg)
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.noise_sigma_range = (float(noise_sigma_range[0]), float(noise_sigma_range[1]))
        self.jpeg_quality_range = (int(jpeg_quality_range[0]), int(jpeg_quality_range[1]))

    @staticmethod
    def _apply_to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim != 3 or img.shape[2] != 3:
            return img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _apply_motion_blur(img: np.ndarray) -> np.ndarray:
        k = random.choice((3, 5, 7))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        angle = random.uniform(0.0, 180.0)
        mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, mat, (k, k))
        ksum = float(kernel.sum())
        if ksum <= 1e-6:
            return img
        kernel /= ksum
        return cv2.filter2D(img, -1, kernel)

    def _apply_gauss_noise(self, img: np.ndarray) -> np.ndarray:
        sigma = random.uniform(*self.noise_sigma_range)
        noise = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
        out = img.astype(np.float32) + noise
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _apply_gamma(self, img: np.ndarray) -> np.ndarray:
        gamma = random.uniform(*self.gamma_range)
        inv = 1.0 / max(gamma, 1e-3)
        lut = np.clip(np.round(((np.arange(256, dtype=np.float32) / 255.0) ** inv) * 255.0), 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    @staticmethod
    def _apply_clahe(img: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if img.ndim == 2 or img.shape[2] == 1:
            return clahe.apply(img)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _apply_jpeg(self, img: np.ndarray) -> np.ndarray:
        q = random.randint(*self.jpeg_quality_range)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return img
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return decoded if decoded is not None else img

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels.get("img")
        if img is None or img.dtype != np.uint8:
            return labels

        if self.p_gray > 0.0 and random.random() < self.p_gray:
            img = self._apply_to_gray(img)
        if self.p_gamma > 0.0 and random.random() < self.p_gamma:
            img = self._apply_gamma(img)
        if self.p_clahe > 0.0 and random.random() < self.p_clahe:
            img = self._apply_clahe(img)
        if self.p_motion_blur > 0.0 and random.random() < self.p_motion_blur:
            img = self._apply_motion_blur(img)
        if self.p_gauss_noise > 0.0 and random.random() < self.p_gauss_noise:
            img = self._apply_gauss_noise(img)
        if self.p_jpeg > 0.0 and random.random() < self.p_jpeg:
            img = self._apply_jpeg(img)

        labels["img"] = img
        return labels


def install_camera_trap_transforms(
    dataset,
    *,
    camera_trap_aug: bool = False,
    watermark_mask: bool = False,
    watermark_mask_prob: float = 0.35,
    watermark_margin: float = 0.08,
    close_degrade_on_close_mosaic: bool = True,
):
    """Attach camera-trap transforms to a YOLODataset instance and preserve them across close_mosaic rebuilds."""
    if not (camera_trap_aug or watermark_mask):
        return dataset

    orig_build = dataset.build_transforms
    wm_transform = CameraTrapWatermarkMask(margin_ratio=watermark_margin, p=watermark_mask_prob) if watermark_mask else None
    degrade_transform = CameraTrapDegrade() if camera_trap_aug else None

    def _inject(compose_obj, hyp):
        # Insert right before the final Format transform (while img is uint8 BGR and instances are pixel xyxy).
        transforms_list = getattr(compose_obj, "transforms", None)
        if not transforms_list:
            return compose_obj
        insert_at = max(0, len(transforms_list) - 1)
        extras = []
        if wm_transform is not None:
            extras.append(wm_transform)
        mosaic_closed = float(getattr(hyp, "mosaic", 1.0)) <= 0.0
        if degrade_transform is not None and not (close_degrade_on_close_mosaic and mosaic_closed):
            extras.append(degrade_transform)
        for offset, tf in enumerate(extras):
            transforms_list.insert(insert_at + offset, tf)
        return compose_obj

    def _wrapped_build_transforms(hyp):
        return _inject(orig_build(hyp), hyp)

    dataset.build_transforms = _wrapped_build_transforms
    # Inject immediately into the already-constructed transforms on this dataset instance.
    if getattr(dataset, "transforms", None) is not None:
        _inject(dataset.transforms, getattr(dataset, "hyp", None))
    return dataset
