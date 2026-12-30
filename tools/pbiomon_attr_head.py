#!/usr/bin/env python3
"""Attribute-decoupled multi-head YOLO detection (V2/V3/V4).

Versions supported cleanly in one head implementation:
- V2 (`use_film=False`): Independent P3/P4/P5 gender & age heads + optional protected AdamW.
- V3 (`use_film=True, film_v4=False`): Shared attribute stem + detached species FiLM + free bias.
- V4 (`use_film=True, film_v4=True`):
  1. Per-task lightweight spatial DWConv residuals (`c_attr=128`) + post-FiLM nonlinear MLP +
     vectorized per-scale (P3/P4/P5) output projections and scale embeddings.
  2. Bounded FiLM (`LayerNorm` + `0.5 * tanh(gamma)`) driven by foreground-gated temperature-
     normalized species distributions to prevent late-epoch scale drift and rare-species norm collapse.
  3. Age -> Gender conditional coupling: detached predicted age distribution `[unk, adult, subadult, juv]`
     conditions the gender FiLM generator (capturing strong biological coupling of juvenile/subadult
     unobservability).
  4. Foreground-sparse pointwise FiLM during training (runs only on TAL `fg_mask` anchors with
     zero-weighted fallback touch for `find_unused_parameters=False` DDP safety), saving ~0.6-0.9 GiB VRAM.
  5. Configurable attribute loss gains and gentle inverse-frequency age direction weights to boost
     minority subadult/juvenile recall on Exact1283 mAP.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors
from ultralytics.utils.torch_utils import unwrap_model


GENDER_TO_IDX = {None: 0, "": 0, "无法区分": 0, "雄性": 1, "雌性": 2}
AGE_TO_IDX = {None: 0, "": 0, "无法区分": 0, "成体": 1, "亚成体": 2, "幼体": 3}

CLS_BIAS_FLOOR = -14.5
CLS_BIAS_CEIL = 2.0


def build_attribute_schema(registry: list[dict[str, Any]]) -> dict[str, Any]:
    """Build deterministic 1-to-1 bijection tables between 1,283 classes and (species, gender, age)."""
    rows = sorted(registry, key=lambda r: int(r["id"]))
    nc = len(rows)
    if [int(r["id"]) for r in rows] != list(range(nc)):
        raise ValueError("Class registry IDs must be contiguous 0..nc-1")

    species_names = sorted({str(r["species"]) for r in rows})
    sp_to_idx = {name: i for i, name in enumerate(species_names)}
    nc_sp = len(species_names)

    cls_to_sp, cls_to_g, cls_to_a = [], [], []
    sp_has_gender = [False] * nc_sp
    sp_has_age = [False] * nc_sp
    seen_tuples = set()

    for r in rows:
        sp_id = sp_to_idx[str(r["species"])]
        g_raw = r.get("gender")
        a_raw = r.get("age")
        if g_raw not in GENDER_TO_IDX:
            raise ValueError(f"Unknown gender value {g_raw!r} in class {r['id']}")
        if a_raw not in AGE_TO_IDX:
            raise ValueError(f"Unknown age value {a_raw!r} in class {r['id']}")
        g_id = GENDER_TO_IDX[g_raw]
        a_id = AGE_TO_IDX[a_raw]
        key = (sp_id, g_id, a_id)
        if key in seen_tuples:
            raise ValueError(f"Duplicate (species, gender, age) tuple in classes.json: {key} for {r['name']}")
        seen_tuples.add(key)
        cls_to_sp.append(sp_id)
        cls_to_g.append(g_id)
        cls_to_a.append(a_id)
        if g_id > 0:
            sp_has_gender[sp_id] = True
        if a_id > 0:
            sp_has_age[sp_id] = True

    return {
        "nc": nc,
        "nc_sp": nc_sp,
        "species_names": species_names,
        "cls_to_sp": cls_to_sp,
        "cls_to_g": cls_to_g,
        "cls_to_a": cls_to_a,
        "sp_has_gender": sp_has_gender,
        "sp_has_age": sp_has_age,
    }


def aggregate_species_train_counts(
    train_class_counts: dict[str, int], cls_to_sp: list[int], nc_sp: int
) -> dict[str, int]:
    """Sum per-class train image counts into per-species image counts."""
    sp_counts = [0] * nc_sp
    for cid, sp_id in enumerate(cls_to_sp):
        sp_counts[sp_id] += int(train_class_counts.get(str(cid), 0))
    return {str(i): sp_counts[i] for i in range(nc_sp)}


def compute_age_direction_weights(
    train_class_counts: dict[str, int],
    cls_to_a: list[int],
    *,
    power: float = 0.25,
    max_weight: float = 2.5,
) -> list[float]:
    """Compute gentle inverse-frequency weights for [adult(1), subadult(2), juvenile(3)]."""
    if power <= 0.0:
        return [1.0, 1.0, 1.0]
    counts = [0, 0, 0]
    for cid, a_id in enumerate(cls_to_a):
        if 1 <= a_id <= 3:
            counts[a_id - 1] += int(train_class_counts.get(str(cid), 0))
    peak = max(counts)
    if peak <= 0:
        return [1.0, 1.0, 1.0]
    weights = []
    for cnt in counts:
        if cnt <= 0:
            weights.append(1.0)
        else:
            w = (peak / float(cnt)) ** float(power)
            weights.append(round(min(float(max_weight), max(1.0, w)), 4))
    return weights


def _decode_age_probs(age_logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Decode raw 4-logit age output [known, adult, subadult, juv] -> 4-way probabilities."""
    a_raw = age_logits.float()
    pk_a = a_raw.narrow(dim, 0, 1).sigmoid()
    p_asj = a_raw.narrow(dim, 1, 3).softmax(dim=dim)
    return torch.cat((1.0 - pk_a, pk_a * p_asj), dim=dim)


def _decode_gender_probs(gender_logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Decode raw 3-logit gender output [known, male, female] -> 3-way probabilities."""
    g_raw = gender_logits.float()
    pk_g = g_raw.narrow(dim, 0, 1).sigmoid()
    p_mf = g_raw.narrow(dim, 1, 2).softmax(dim=dim)
    return torch.cat((1.0 - pk_g, pk_g * p_mf), dim=dim)


class AttrDetect(Detect):
    """Multi-head YOLO detection layer: Box (DFL) + Species (431) + Gender & Age."""

    def __init__(
        self,
        nc: int = 1283,
        nc_sp: int = 431,
        reg_max: int = 16,
        ch: list[int] | tuple[int, ...] = (),
        schema: dict[str, Any] | None = None,
        use_film: bool = True,
        c_attr: int = 128,
        sp_emb_dim: int = 64,
        film_v4: bool = False,
        sp_temp: float = 0.5,
        attr_gender_gain: float | None = None,
        attr_age_gain: float | None = None,
        attr_known_weight: float | None = None,
        attr_dropout: float = 0.0,
        attr_label_smoothing: float = 0.0,
    ):
        # Build cv2 (box) and cv3 (species) using Detect.__init__ with nc=nc_sp
        super().__init__(nc=nc_sp, reg_max=reg_max, end2end=False, ch=ch)
        self.nc = int(nc)
        self.nc_sp = int(nc_sp)
        self.no = self.nc + self.reg_max * 4
        self.use_film = bool(use_film)
        self.film_v4 = bool(film_v4) and self.use_film
        self.c_attr = int(c_attr)
        self.sp_emb_dim = int(sp_emb_dim)
        self.sp_temp = float(sp_temp)
        self.attr_gender_gain = (
            float(attr_gender_gain) if attr_gender_gain is not None else (0.30 if self.film_v4 else 0.15)
        )
        self.attr_age_gain = (
            float(attr_age_gain) if attr_age_gain is not None else (0.30 if self.film_v4 else 0.15)
        )
        self.attr_known_weight = (
            float(attr_known_weight)
            if attr_known_weight is not None
            else (0.35 if self.film_v4 else (0.40 if self.use_film else 0.30))
        )
        self.attr_dropout = float(attr_dropout)
        self.attr_label_smoothing = float(attr_label_smoothing)

        c3 = max(ch[0], min(self.nc_sp, 100)) if ch else 256

        if self.film_v4:
            self._init_v4_film_modules(ch, c3)
        elif self.use_film:
            self._init_v3_film_modules(ch, c3)
        else:
            self._init_v2_modules(ch)

        if schema is not None:
            cls_to_sp = torch.tensor(schema["cls_to_sp"], dtype=torch.long)
            cls_to_g = torch.tensor(schema["cls_to_g"], dtype=torch.long)
            cls_to_a = torch.tensor(schema["cls_to_a"], dtype=torch.long)
            sp_has_gender = torch.tensor(schema["sp_has_gender"], dtype=torch.bool)
            sp_has_age = torch.tensor(schema["sp_has_age"], dtype=torch.bool)
        else:
            cls_to_sp = torch.zeros(self.nc, dtype=torch.long)
            cls_to_g = torch.zeros(self.nc, dtype=torch.long)
            cls_to_a = torch.zeros(self.nc, dtype=torch.long)
            sp_has_gender = torch.zeros(self.nc_sp, dtype=torch.bool)
            sp_has_age = torch.zeros(self.nc_sp, dtype=torch.bool)

        cls_to_ga = cls_to_g * 4 + cls_to_a
        sp_valid_ga = torch.zeros((self.nc_sp, 12), dtype=torch.float32)
        if schema is not None:
            sp_valid_ga[cls_to_sp, cls_to_ga] = 1.0
        else:
            sp_valid_ga[:, 0] = 1.0

        self.register_buffer("cls_to_sp", cls_to_sp)
        self.register_buffer("cls_to_g", cls_to_g)
        self.register_buffer("cls_to_a", cls_to_a)
        self.register_buffer("cls_to_ga", cls_to_ga)
        self.register_buffer("sp_valid_ga", sp_valid_ga)
        self.register_buffer("sp_has_gender", sp_has_gender)
        self.register_buffer("sp_has_age", sp_has_age)
        self.register_buffer("age_dir_weights", torch.ones(3, dtype=torch.float32))

    def _init_v4_film_modules(self, ch: list[int] | tuple[int, ...], c3: int):
        # Shared spatial attribute stem + detached species stem residual
        self.cv3_attr_stem = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, self.c_attr, 1)),
                nn.Sequential(DWConv(self.c_attr, self.c_attr, 3), Conv(self.c_attr, self.c_attr, 1)),
            )
            for x in ch
        )
        self.sp_proj_attr = nn.ModuleList(Conv(c3, self.c_attr, 1) for _ in ch)

        # Per-task lightweight spatial DWConv residuals (zero-init BN gamma -> exact identity at step 0)
        self.age_dw = nn.ModuleList(DWConv(self.c_attr, self.c_attr, 3) for _ in ch)
        self.gender_dw = nn.ModuleList(DWConv(self.c_attr, self.c_attr, 3) for _ in ch)
        for mod in (*self.age_dw, *self.gender_dw):
            nn.init.zeros_(mod.bn.weight)

        # Normalized species embedding + FPN scale embedding
        self.sp_emb_proj = nn.Sequential(
            nn.Linear(self.nc_sp, self.sp_emb_dim, bias=False),
            nn.SiLU(inplace=True),
        )
        self.scale_emb = nn.Parameter(torch.zeros(self.nl, self.sp_emb_dim))

        # Bounded FiLM + LayerNorm + residual MLP + vectorized per-scale linear readouts
        self.age_norm = nn.LayerNorm(self.c_attr)
        self.age_film = nn.Linear(self.sp_emb_dim, 2 * self.c_attr)
        self.age_mlp = nn.Sequential(nn.Linear(self.c_attr, self.c_attr), nn.SiLU(inplace=True))
        self.age_out_weight = nn.Parameter(torch.empty(self.nl, 4, self.c_attr))
        self.age_out_bias = nn.Parameter(torch.zeros(self.nl, 4))

        # Gender FiLM conditioned on species embedding + detached 4-way predicted age distribution
        self.gender_norm = nn.LayerNorm(self.c_attr)
        self.gender_film = nn.Linear(self.sp_emb_dim + 4, 2 * self.c_attr)
        self.gender_mlp = nn.Sequential(nn.Linear(self.c_attr, self.c_attr), nn.SiLU(inplace=True))
        self.gender_out_weight = nn.Parameter(torch.empty(self.nl, 3, self.c_attr))
        self.gender_out_bias = nn.Parameter(torch.zeros(self.nl, 3))

        # Zero-init FiLM generators and calm-init residual MLP/readouts for exact identity start
        for layer in (self.age_film, self.gender_film):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for mlp in (self.age_mlp, self.gender_mlp):
            nn.init.normal_(mlp[0].weight, 0.0, 0.01)
            nn.init.zeros_(mlp[0].bias)
        nn.init.normal_(self.age_out_weight, 0.0, 0.01)
        nn.init.normal_(self.gender_out_weight, 0.0, 0.01)

    def _init_v3_film_modules(self, ch: list[int] | tuple[int, ...], c3: int):
        self.cv3_attr_stem = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, self.c_attr, 1)),
                nn.Sequential(DWConv(self.c_attr, self.c_attr, 3), Conv(self.c_attr, self.c_attr, 1)),
            )
            for x in ch
        )
        self.sp_proj_attr = nn.ModuleList(Conv(c3, self.c_attr, 1) for _ in ch)
        self.sp_emb_proj = nn.Sequential(
            nn.Conv1d(self.nc_sp, self.sp_emb_dim, 1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.gender_film = nn.Conv1d(self.sp_emb_dim, 2 * self.c_attr, 1)
        self.age_film = nn.Conv1d(self.sp_emb_dim, 2 * self.c_attr, 1)
        self.gender_out = nn.Conv1d(self.c_attr, 3, 1)
        self.age_out = nn.Conv1d(self.c_attr, 4, 1)
        for layer in (self.gender_film, self.age_film):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _init_v2_modules(self, ch: list[int] | tuple[int, ...]):
        c_v2 = max(64, min(128, ch[0] // 2)) if ch else 64
        self.cv3_gender = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c_v2, 1)),
                nn.Sequential(DWConv(c_v2, c_v2, 3), Conv(c_v2, c_v2, 1)),
                nn.Conv2d(c_v2, 3, 1),
            )
            for x in ch
        )
        self.cv3_age = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c_v2, 1)),
                nn.Sequential(DWConv(c_v2, c_v2, 3), Conv(c_v2, c_v2, 1)),
                nn.Conv2d(c_v2, 4, 1),
            )
            for x in ch
        )

    def _compute_species_embedding_v4(self, sp_logits: torch.Tensor) -> torch.Tensor:
        """Foreground-gated temperature-normalized species distribution -> embedding."""
        sp_f = sp_logits.detach().float()
        fg_gate = sp_f.sigmoid().amax(dim=-1, keepdim=True)
        p_norm = F.softmax(sp_f / self.sp_temp, dim=-1) * fg_gate
        return self.sp_emb_proj(p_norm.to(sp_logits.dtype))

    def predict_attributes_sparse_v4(
        self,
        sp_logits: torch.Tensor,
        h_age: torch.Tensor,
        h_gender: torch.Tensor,
        scale_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run V4 Age -> Gender bounded FiLM on sparse (M, C) foreground tokens."""
        e_sp = self._compute_species_embedding_v4(sp_logits) + self.scale_emb[scale_idx].to(h_age.dtype)

        a_gamma, a_beta = self.age_film(e_sp).chunk(2, dim=-1)
        a_mod = (1.0 + 0.5 * torch.tanh(a_gamma)) * self.age_norm(h_age) + a_beta
        a_feat = a_mod + self.age_mlp(a_mod)
        drop_p = float(getattr(self, "attr_dropout", 0.0))
        if drop_p > 0.0 and self.training:
            a_feat = F.dropout(a_feat, p=drop_p, training=True)
        age = torch.einsum("mc,mkc->mk", a_feat, self.age_out_weight[scale_idx]) + self.age_out_bias[scale_idx]

        p_age_det = _decode_age_probs(age.detach(), dim=-1).to(e_sp.dtype)
        e_ga = torch.cat((e_sp, p_age_det), dim=-1)
        g_gamma, g_beta = self.gender_film(e_ga).chunk(2, dim=-1)
        g_mod = (1.0 + 0.5 * torch.tanh(g_gamma)) * self.gender_norm(h_gender) + g_beta
        g_feat = g_mod + self.gender_mlp(g_mod)
        if drop_p > 0.0 and self.training:
            g_feat = F.dropout(g_feat, p=drop_p, training=True)
        gender = (
            torch.einsum("mc,mkc->mk", g_feat, self.gender_out_weight[scale_idx]) + self.gender_out_bias[scale_idx]
        )
        return gender, age

    def _predict_attributes_dense_v4(
        self,
        scores: torch.Tensor,
        h_age_list: list[torch.Tensor],
        h_gender_list: list[torch.Tensor],
        scale_sizes: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run V4 Age -> Gender bounded FiLM per scale during inference via fast cuBLAS GEMM."""
        scores_t = scores.transpose(1, 2)  # (B, N, nc_sp)
        e_sp_all = self._compute_species_embedding_v4(scores_t)  # (B, N, sp_emb_dim)

        gender_out_list, age_out_list = [], []
        offset = 0
        for s_idx, n_s in enumerate(scale_sizes):
            e_sp = e_sp_all[:, offset : offset + n_s] + self.scale_emb[s_idx].to(e_sp_all.dtype)
            h_a = h_age_list[s_idx].transpose(1, 2)  # (B, n_s, c_attr)
            h_g = h_gender_list[s_idx].transpose(1, 2)

            a_gamma, a_beta = self.age_film(e_sp).chunk(2, dim=-1)
            a_mod = (1.0 + 0.5 * torch.tanh(a_gamma)) * self.age_norm(h_a) + a_beta
            a_feat = a_mod + self.age_mlp(a_mod)
            age_s = F.linear(a_feat, self.age_out_weight[s_idx], self.age_out_bias[s_idx])  # (B, n_s, 4)

            p_age_det = _decode_age_probs(age_s.detach(), dim=-1).to(e_sp.dtype)
            e_ga = torch.cat((e_sp, p_age_det), dim=-1)
            g_gamma, g_beta = self.gender_film(e_ga).chunk(2, dim=-1)
            g_mod = (1.0 + 0.5 * torch.tanh(g_gamma)) * self.gender_norm(h_g) + g_beta
            g_feat = g_mod + self.gender_mlp(g_mod)
            gender_s = F.linear(g_feat, self.gender_out_weight[s_idx], self.gender_out_bias[s_idx])  # (B, n_s, 3)

            age_out_list.append(age_s.transpose(1, 2))
            gender_out_list.append(gender_s.transpose(1, 2))
            offset += n_s

        return torch.cat(gender_out_list, dim=-1), torch.cat(age_out_list, dim=-1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)

        if getattr(self, "film_v4", False):
            sp_scores_list, h_age_list, h_gender_list, scale_sizes = [], [], [], []
            for i in range(self.nl):
                branch = cls_head[i]
                sp_feat = branch[1](branch[0](x[i]))
                sp_logits = branch[2](sp_feat)
                sp_flat = sp_logits.view(bs, self.nc_sp, -1)
                sp_scores_list.append(sp_flat)
                scale_sizes.append(sp_flat.shape[-1])

                h_base = self.cv3_attr_stem[i](x[i]) + self.sp_proj_attr[i](sp_feat.detach())
                h_age_list.append((h_base + self.age_dw[i](h_base)).view(bs, self.c_attr, -1))
                h_gender_list.append((h_base + self.gender_dw[i](h_base)).view(bs, self.c_attr, -1))

            scores = torch.cat(sp_scores_list, dim=-1)  # (B, 431, N)
            if self.training:
                # Defer pointwise FiLM + MLP to TAL foreground anchors inside AttrDetectionLoss.
                scale_idx = torch.cat(
                    [torch.full((n_s,), i, dtype=torch.long, device=scores.device) for i, n_s in enumerate(scale_sizes)]
                )
                return {
                    "boxes": boxes,
                    "scores": scores,
                    "h_age": torch.cat(h_age_list, dim=-1),
                    "h_gender": torch.cat(h_gender_list, dim=-1),
                    "scale_idx": scale_idx,
                    "feats": x,
                }
            gender, age = self._predict_attributes_dense_v4(scores, h_age_list, h_gender_list, scale_sizes)
            return {"boxes": boxes, "scores": scores, "gender": gender, "age": age, "feats": x}

        if getattr(self, "use_film", False):
            sp_scores_list, ha_list = [], []
            for i in range(self.nl):
                branch = cls_head[i]
                sp_feat = branch[1](branch[0](x[i]))
                sp_logits = branch[2](sp_feat)
                sp_scores_list.append(sp_logits.view(bs, self.nc_sp, -1))

                h_attr = self.cv3_attr_stem[i](x[i]) + self.sp_proj_attr[i](sp_feat.detach())
                ha_list.append(h_attr.view(bs, self.c_attr, -1))

            scores = torch.cat(sp_scores_list, dim=-1)  # (B, 431, N)
            h_all = torch.cat(ha_list, dim=-1)          # (B, c_attr, N)

            p_sp_det = scores.detach().sigmoid()
            e_sp = self.sp_emb_proj(p_sp_det)  # (B, sp_emb_dim, N)

            g_gamma, g_beta = self.gender_film(e_sp).chunk(2, dim=1)
            a_gamma, a_beta = self.age_film(e_sp).chunk(2, dim=1)

            gender = self.gender_out((1.0 + g_gamma) * h_all + g_beta)  # (B, 3, N)
            age = self.age_out((1.0 + a_gamma) * h_all + a_beta)        # (B, 4, N)
            return {"boxes": boxes, "scores": scores, "gender": gender, "age": age, "feats": x}

        scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc_sp, -1) for i in range(self.nl)], dim=-1)
        gender = torch.cat([self.cv3_gender[i](x[i]).view(bs, 3, -1) for i in range(self.nl)], dim=-1)
        age = torch.cat([self.cv3_age[i](x[i]).view(bs, 4, -1) for i in range(self.nl)], dim=-1)
        return {"boxes": boxes, "scores": scores, "gender": gender, "age": age, "feats": x}

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        p_sp = x["scores"].float().sigmoid()  # (B, nc_sp, N)
        p_g = _decode_gender_probs(x["gender"], dim=1)  # (B, 3, N)
        p_a = _decode_age_probs(x["age"], dim=1)        # (B, 4, N)

        ga = (p_g.unsqueeze(2) * p_a.unsqueeze(1)).flatten(1, 2)  # (B, 12, N)
        denom = torch.einsum("sk,bkn->bsn", self.sp_valid_ga.float(), ga).clamp_(min=1e-6)  # (B, 431, N)
        p_sp_norm = (p_sp / denom).to(dbox.dtype)
        ga_out = ga.to(dbox.dtype)
        p_1283 = p_sp_norm[:, self.cls_to_sp] * ga_out[:, self.cls_to_ga]
        return torch.cat((dbox, p_1283), dim=1)

    def _zero_attr_output_bias(self):
        if getattr(self, "film_v4", False):
            self.age_out_bias.data.zero_()
            self.gender_out_bias.data.zero_()
        elif getattr(self, "use_film", False):
            self.gender_out.bias.data.zero_()
            self.age_out.bias.data.zero_()
        else:
            for g_head in self.cv3_gender:
                g_head[-1].bias.data.zero_()
            for a_head in self.cv3_age:
                a_head[-1].bias.data.zero_()

    def bias_init(self):
        """Standard Ultralytics Detect bias_init scaled to nc_sp=431 (lets all biases train freely)."""
        for i, (a, b) in enumerate(zip(self.cv2, self.cv3)):
            a[-1].bias.data[:] = 2.0
            stride_val = float(self.stride[i]) if float(self.stride[i]) > 0 else float(8 * (2**i))
            b[-1].bias.data[: self.nc_sp] = math.log(5.0 / self.nc_sp / (640.0 / stride_val) ** 2)
        self._zero_attr_output_bias()

    def init_species_prior_bias(
        self,
        sp_train_counts: dict[str, int],
        total_train_images: int,
        avg_objs_per_image: float = 1.2,
        min_bias: float = -13.2,
        max_bias: float = -5.5,
    ):
        """Optional frequency-prior bias initialization (used only when free_bias=False)."""
        denom_imgs = max(float(total_train_images), 1.0)
        counts = torch.tensor(
            [max(float(sp_train_counts.get(str(s), 0)), 0.5) for s in range(self.nc_sp)],
            dtype=torch.float32,
        )
        freq = counts / denom_imgs
        with torch.no_grad():
            for i, branch in enumerate(self.cv3):
                stride_val = float(self.stride[i]) if float(self.stride[i]) > 0 else float(8 * (2**i))
                grid_cells = (640.0 / stride_val) ** 2
                pi = (freq * avg_objs_per_image / grid_cells).clamp(min=1.5e-6, max=0.05)
                prior_b = (-torch.log((1.0 - pi) / pi)).clamp(min=min_bias, max=max_bias)
                branch[-1].bias.data.copy_(prior_b.to(device=branch[-1].bias.device, dtype=branch[-1].bias.dtype))
            self._zero_attr_output_bias()


class AttrDetectionLoss(v8DetectionLoss):
    """Detection loss for AttrDetect: TAL + BCE on 431 species + quality-weighted masked Gender/Age loss."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        m = model.model[-1]
        if not isinstance(m, AttrDetect):
            raise TypeError(f"AttrDetectionLoss requires AttrDetect head, got {type(m).__name__}")
        self.head = m
        self.nc = m.nc_sp
        self.no = m.nc_sp + m.reg_max * 4
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "attr_loss")
        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
            topk2=tal_topk2,
        )
        default_g = getattr(m, "attr_gender_gain", 0.15)
        default_a = getattr(m, "attr_age_gain", 0.15)
        default_kw = getattr(m, "attr_known_weight", 0.4 if getattr(m, "use_film", False) else 0.3)
        self.attr_gender_gain = float(getattr(self.hyp, "cls_gender", default_g))
        self.attr_age_gain = float(getattr(self.hyp, "cls_age", default_a))
        self.known_weight = float(getattr(self.hyp, "attr_known_weight", default_kw))
        self.attr_label_smoothing = float(
            getattr(self.hyp, "attr_label_smoothing", getattr(m, "attr_label_smoothing", 0.0))
        )

    @staticmethod
    def _weighted_mean(per_sample_loss: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        w = weights.float().clamp(min=0.05)
        return (per_sample_loss * w).sum() / w.sum().clamp(min=1e-6)

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        loss = torch.zeros(4, device=self.device)  # box, cls_sp, dfl, attr
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()

        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_cls_raw, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        cls_to_sp = self.head.cls_to_sp.to(self.device)
        cls_to_g = self.head.cls_to_g.to(self.device)
        cls_to_a = self.head.cls_to_a.to(self.device)
        sp_has_gender = self.head.sp_has_gender.to(self.device)
        sp_has_age = self.head.sp_has_age.to(self.device)

        gt_cls_idx = gt_cls_raw.squeeze(-1).long().clamp(min=0, max=self.head.nc - 1)
        gt_sp = cls_to_sp[gt_cls_idx]
        gt_g = cls_to_g[gt_cls_idx]
        gt_a = cls_to_a[gt_cls_idx]
        gt_labels_sp = gt_sp.unsqueeze(-1).to(gt_cls_raw.dtype)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels_sp,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)

        # 1. Species BCE loss
        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        # 2. Box + DFL loss
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        # 3. Quality-weighted conditional masked attribute loss (always touch all params for DDP safety)
        sparse_v4 = "h_age" in preds and "h_gender" in preds
        if sparse_v4:
            h_age_all = preds["h_age"].permute(0, 2, 1)       # (B, N, C)
            h_gender_all = preds["h_gender"].permute(0, 2, 1) # (B, N, C)
            scale_idx_all = preds["scale_idx"]                # (N,)
            attr_loss = (h_age_all.sum() + h_gender_all.sum()) * 0.0
            if fg_mask.any():
                sp_fg = pred_scores[fg_mask]
                ha_fg = h_age_all[fg_mask]
                hg_fg = h_gender_all[fg_mask]
                sc_fg = scale_idx_all.unsqueeze(0).expand_as(fg_mask)[fg_mask]
                pg_fg, pa_fg = self.head.predict_attributes_sparse_v4(sp_fg, ha_fg, hg_fg, sc_fg)
                pg_fg = pg_fg.float()
                pa_fg = pa_fg.float()
                attr_loss = attr_loss + (pg_fg.sum() + pa_fg.sum()) * 0.0
            else:
                # Guarantee every V4 pointwise FiLM/readout parameter participates in backward on empty batches.
                pg_d, pa_d = self.head.predict_attributes_sparse_v4(
                    pred_scores[0:1, 0], h_age_all[0:1, 0], h_gender_all[0:1, 0], scale_idx_all[0:1]
                )
                attr_loss = attr_loss + (pg_d.sum() + pa_d.sum()) * 0.0
                pg_fg = pa_fg = None
        else:
            pred_gender = preds["gender"].permute(0, 2, 1).contiguous()
            pred_age = preds["age"].permute(0, 2, 1).contiguous()
            attr_loss = (pred_gender.sum() + pred_age.sum()) * 0.0
            pg_fg = pred_gender[fg_mask].float() if fg_mask.any() else None
            pa_fg = pred_age[fg_mask].float() if fg_mask.any() else None

        if fg_mask.any():
            b_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(fg_mask)[fg_mask]
            gt_idx = target_gt_idx[fg_mask].long()
            fg_sp = gt_sp[b_idx, gt_idx]
            fg_g = gt_g[b_idx, gt_idx]
            fg_a = gt_a[b_idx, gt_idx]
            fg_q = target_scores[fg_mask].sum(dim=-1).float().detach()

            # Gender direction CE: ONLY on boxes labeled male(1) or female(2), weighted by TAL quality
            mg = fg_g > 0
            if mg.any():
                ce_g = F.cross_entropy(
                    pg_fg[mg, 1:3], fg_g[mg] - 1, reduction="none", label_smoothing=self.attr_label_smoothing
                )
                attr_loss = attr_loss + self.attr_gender_gain * self._weighted_mean(ce_g, fg_q[mg])
            # Gender observability BCE: ONLY on species with gendered variants
            mgk = sp_has_gender[fg_sp]
            if mgk.any():
                bce_gk = F.binary_cross_entropy_with_logits(
                    pg_fg[mgk, 0], (fg_g[mgk] > 0).float(), reduction="none"
                )
                attr_loss = attr_loss + (self.known_weight * self.attr_gender_gain) * self._weighted_mean(
                    bce_gk, fg_q[mgk]
                )

            # Age direction CE: ONLY on boxes labeled adult(1), subadult(2), or juvenile(3)
            ma = fg_a > 0
            if ma.any():
                age_w = getattr(self.head, "age_dir_weights", None)
                age_w = age_w.to(device=self.device, dtype=torch.float32) if age_w is not None else None
                ce_a = F.cross_entropy(
                    pa_fg[ma, 1:4],
                    fg_a[ma] - 1,
                    weight=age_w,
                    reduction="none",
                    label_smoothing=self.attr_label_smoothing,
                )
                attr_loss = attr_loss + self.attr_age_gain * self._weighted_mean(ce_a, fg_q[ma])
            # Age observability BCE: ONLY on species with age variants
            mak = sp_has_age[fg_sp]
            if mak.any():
                bce_ak = F.binary_cross_entropy_with_logits(
                    pa_fg[mak, 0], (fg_a[mak] > 0).float(), reduction="none"
                )
                attr_loss = attr_loss + (self.known_weight * self.attr_age_gain) * self._weighted_mean(
                    bce_ak, fg_q[mak]
                )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        loss[3] = attr_loss

        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


_HOOK_INSTALLED = False


def install_attr_criterion_hook():
    """Idempotently patch DetectionModel.init_criterion to return AttrDetectionLoss for AttrDetect heads."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    from ultralytics.nn.tasks import DetectionModel

    orig_init_criterion = DetectionModel.init_criterion

    def _patched_init_criterion(self):
        if isinstance(self.model[-1], AttrDetect):
            return AttrDetectionLoss(self)
        return orig_init_criterion(self)

    DetectionModel.init_criterion = _patched_init_criterion
    _HOOK_INSTALLED = True


def upgrade_model_to_attr_detect(
    model: nn.Module,
    registry: list[dict[str, Any]],
    train_class_counts: dict[str, int],
    total_train_images: int,
    seed: int = 0,
    *,
    use_film: bool = True,
    c_attr: int = 128,
    sp_emb_dim: int = 64,
    free_bias: bool = True,
    film_v4: bool = False,
    sp_temp: float = 0.5,
    age_balance_power: float = 0.0,
    cls_gender: float | None = None,
    cls_age: float | None = None,
    attr_known_weight: float | None = None,
    attr_dropout: float = 0.0,
    attr_label_smoothing: float = 0.0,
    source_head: nn.Module | None = None,
) -> dict[str, Any]:
    """Replace Detect head in-place with AttrDetect while preserving pretrained box & cls stem weights.

    When `source_head` is a compatible pretrained `AttrDetect` (e.g. Stage-2 warm-start from V4
    `best_archive.pt`), copies its full state_dict verbatim without re-initializing head biases.
    """
    install_attr_criterion_hook()
    old_head = model.model[-1]
    if isinstance(old_head, AttrDetect):
        return {
            "nc": old_head.nc,
            "nc_sp": old_head.nc_sp,
            "use_film": getattr(old_head, "use_film", False),
            "film_v4": getattr(old_head, "film_v4", False),
            "already_upgraded": True,
        }
    if not isinstance(old_head, Detect):
        raise TypeError(f"Expected Detect head to upgrade, got {type(old_head).__name__}")

    schema = build_attribute_schema(registry)
    ch = [int(branch[0].conv.in_channels) for branch in old_head.cv2]
    new_head = AttrDetect(
        nc=schema["nc"],
        nc_sp=schema["nc_sp"],
        reg_max=int(old_head.reg_max),
        ch=ch,
        schema=schema,
        use_film=use_film,
        c_attr=c_attr,
        sp_emb_dim=sp_emb_dim,
        film_v4=film_v4,
        sp_temp=sp_temp,
        attr_gender_gain=cls_gender,
        attr_age_gain=cls_age,
        attr_known_weight=attr_known_weight,
        attr_dropout=attr_dropout,
        attr_label_smoothing=attr_label_smoothing,
    )
    new_head.i = old_head.i
    new_head.f = old_head.f
    new_head.type = "pbiomon_attr_head.AttrDetect"
    new_head.stride = old_head.stride.clone()
    new_head.inplace = getattr(old_head, "inplace", True)

    age_weights = compute_age_direction_weights(
        train_class_counts, schema["cls_to_a"], power=float(age_balance_power)
    )
    warm_started = False
    if isinstance(source_head, AttrDetect):
        src_sd = source_head.state_dict()
        dst_sd = new_head.state_dict()
        if src_sd.keys() != dst_sd.keys() or any(src_sd[k].shape != dst_sd[k].shape for k in dst_sd):
            raise ValueError(
                "Warm-start AttrDetect checkpoint architecture disagrees with requested AttrDetect config"
            )
        cast_sd = {k: src_sd[k].to(device=dst_sd[k].device, dtype=dst_sd[k].dtype) for k in dst_sd}
        new_head.load_state_dict(cast_sd, strict=True)
        with torch.no_grad():
            if float(age_balance_power) > 0.0:
                new_head.age_dir_weights.copy_(torch.tensor(age_weights, dtype=torch.float32))
            for k in dst_sd:
                if k == "age_dir_weights" and float(age_balance_power) > 0.0:
                    continue
                if not torch.equal(new_head.state_dict()[k].cpu(), cast_sd[k].cpu()):
                    raise ValueError(f"Warm-start AttrDetect weight verification failed on {k}")
        warm_started = True
    else:
        with torch.no_grad():
            new_head.age_dir_weights.copy_(torch.tensor(age_weights, dtype=torch.float32))
            for old_b, new_b in zip(old_head.cv2, new_head.cv2):
                if old_b.state_dict().keys() == new_b.state_dict().keys():
                    try:
                        new_b.load_state_dict(old_b.state_dict())
                    except RuntimeError:
                        pass
            for old_c, new_c in zip(old_head.cv3, new_head.cv3):
                for idx in range(min(len(old_c), len(new_c)) - 1):
                    try:
                        new_c[idx].load_state_dict(old_c[idx].state_dict())
                    except RuntimeError:
                        pass
            if isinstance(old_head.dfl, nn.Module) and isinstance(new_head.dfl, nn.Module):
                try:
                    new_head.dfl.load_state_dict(old_head.dfl.state_dict())
                except RuntimeError:
                    pass
            gen = torch.Generator()
            gen.manual_seed(int(seed))
            for branch in new_head.cv3:
                conv_out = branch[-1]
                w = torch.empty(conv_out.weight.shape, dtype=torch.float32).normal_(0.0, 0.01, generator=gen)
                conv_out.weight.copy_(w.to(device=conv_out.weight.device, dtype=conv_out.weight.dtype))
            if new_head.film_v4:
                for param in (new_head.age_out_weight, new_head.gender_out_weight):
                    w = torch.empty(param.shape, dtype=torch.float32).normal_(0.0, 0.01, generator=gen)
                    param.copy_(w.to(device=param.device, dtype=param.dtype))
            elif use_film:
                for out_conv in (new_head.gender_out, new_head.age_out):
                    w = torch.empty(out_conv.weight.shape, dtype=torch.float32).normal_(0.0, 0.01, generator=gen)
                    out_conv.weight.copy_(w.to(device=out_conv.weight.device, dtype=out_conv.weight.dtype))
            else:
                for heads_list in (new_head.cv3_gender, new_head.cv3_age):
                    for branch in heads_list:
                        conv_out = branch[-1]
                        w = torch.empty(conv_out.weight.shape, dtype=torch.float32).normal_(0.0, 0.01, generator=gen)
                        conv_out.weight.copy_(w.to(device=conv_out.weight.device, dtype=conv_out.weight.dtype))

    sp_counts = aggregate_species_train_counts(train_class_counts, schema["cls_to_sp"], schema["nc_sp"])
    if not warm_started:
        if free_bias:
            new_head.bias_init()
        else:
            new_head.init_species_prior_bias(sp_counts, total_train_images)
    new_head.to(next(old_head.parameters()).device)
    model.model[-1] = new_head
    model.nc = schema["nc"]
    if hasattr(model, "criterion"):
        delattr(model, "criterion")
    return {
        "nc": schema["nc"],
        "nc_sp": schema["nc_sp"],
        "use_film": bool(use_film),
        "film_v4": bool(new_head.film_v4),
        "c_attr": int(c_attr),
        "sp_emb_dim": int(sp_emb_dim),
        "sp_temp": float(sp_temp),
        "free_bias": bool(free_bias),
        "warm_started": warm_started,
        "attr_gender_gain": new_head.attr_gender_gain,
        "attr_age_gain": new_head.attr_age_gain,
        "attr_known_weight": new_head.attr_known_weight,
        "attr_dropout": new_head.attr_dropout,
        "attr_label_smoothing": new_head.attr_label_smoothing,
        "age_dir_weights": [round(float(x), 4) for x in new_head.age_dir_weights.tolist()],
        "channels": ch,
        "species_with_gender": int(sum(schema["sp_has_gender"])),
        "species_with_age": int(sum(schema["sp_has_age"])),
        "sp_train_counts": sp_counts,
    }


def build_protected_adamw(
    model: nn.Module,
    lr: float = 0.001,
    momentum: float = 0.9,
    decay: float = 0.01,
    cls_bias_eps: float = 1e-2,
) -> torch.optim.AdamW:
    """Optional protected AdamW (used only when protected_adamw=True; V3/V4 use standard free AdamW)."""
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    raw_model = unwrap_model(model)
    head = raw_model.model[-1]
    species_cls_bias_ids = set()
    for branch in getattr(head, "cv3", []) or []:
        if branch[-1].bias is not None:
            species_cls_bias_ids.add(id(branch[-1].bias))
    for branch in getattr(head, "one2one_cv3", []) or []:
        if branch[-1].bias is not None:
            species_cls_bias_ids.add(id(branch[-1].bias))

    g_weight, g_bn, g_bias, g_cls_bias = [], [], [], []
    for module_name, module in raw_model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            fullname = f"{module_name}.{param_name}" if module_name else param_name
            if id(param) in species_cls_bias_ids:
                g_cls_bias.append(param)
            elif "bias" in fullname:
                g_bias.append(param)
            elif isinstance(module, bn) or "logit_scale" in fullname:
                g_bn.append(param)
            else:
                g_weight.append(param)

    betas = (momentum, 0.999)
    param_groups = [
        {"params": g_weight, "lr": lr, "betas": betas, "weight_decay": decay, "eps": 1e-8, "param_group": "weight"},
        {"params": g_bn, "lr": lr, "betas": betas, "weight_decay": 0.0, "eps": 1e-8, "param_group": "bn"},
        {"params": g_bias, "lr": lr, "betas": betas, "weight_decay": 0.0, "eps": 1e-8, "param_group": "bias"},
    ]
    if g_cls_bias:
        param_groups.append({
            "params": g_cls_bias,
            "lr": lr,
            "betas": betas,
            "weight_decay": 0.0,
            "eps": float(cls_bias_eps),
            "param_group": "cls_bias",
        })

    optimizer = torch.optim.AdamW(param_groups, fused=False)
    LOGGER.info(
        f"{colorstr('optimizer:')} Protected AdamW(lr={lr}, betas={betas}, wd={decay}, cls_bias_eps={cls_bias_eps}) "
        f"groups: weight={len(g_weight)}, bn={len(g_bn)}, bias={len(g_bias)}, cls_bias={len(g_cls_bias)}"
    )
    return optimizer


def clamp_species_cls_bias(model: nn.Module, min_val: float = CLS_BIAS_FLOOR, max_val: float = CLS_BIAS_CEIL):
    """Hard safety clamp on species output bias (only registered when protected_adamw=True)."""
    raw_model = unwrap_model(model)
    layers = getattr(raw_model, "model", None)
    if not layers:
        return
    head = layers[-1]
    with torch.no_grad():
        for attr in ("cv3", "one2one_cv3"):
            for branch in getattr(head, attr, []) or []:
                if branch[-1].bias is not None:
                    branch[-1].bias.data.clamp_(min=min_val, max=max_val)


def compute_split_cohort_report(
    exact_stats: dict[str, list[np.ndarray]],
    sp_stats: dict[str, list[np.ndarray]],
    im_is_archive: list[bool],
    attr_counts_per_img: list[tuple[int, int, int, int]],
    train_class_counts: dict[str, int],
    sp_train_counts: dict[str, int],
    bucket_fn,
) -> dict[str, Any]:
    """Compute leak-free test-archive and reference test-legacy exact + species + attribute metrics."""
    from ultralytics.utils.metrics import ap_per_class

    n_imgs = len(im_is_archive)
    if n_imgs == 0 or len(exact_stats.get("tp", [])) != n_imgs:
        return {}

    def _eval_subset(indices: list[int]) -> dict[str, Any]:
        if not indices:
            return {"images": 0}
        out: dict[str, Any] = {"images": len(indices)}
        tp = np.concatenate([exact_stats["tp"][i] for i in indices], axis=0)
        conf = np.concatenate([exact_stats["conf"][i] for i in indices], axis=0)
        pcls = np.concatenate([exact_stats["pred_cls"][i] for i in indices], axis=0)
        tcls = np.concatenate([exact_stats["target_cls"][i] for i in indices], axis=0)
        if len(tcls) > 0:
            res = ap_per_class(tp, conf, pcls, tcls, plot=False)
            p_c, r_c, ap_mat, ap_idx = res[2], res[3], res[5], res[6]
            ap50_c = ap_mat[:, 0]
            ap_c = ap_mat.mean(1)
            nt_per_class = np.bincount(tcls.astype(int), minlength=max(int(tcls.max()) + 1, 1283))
            buckets = bucket_fn(ap_idx, ap50_c, ap_c, p_c, r_c, nt_per_class, train_class_counts)
            out["exact_1283"] = {
                "targets": int(len(tcls)),
                "classes": int(len(ap_idx)),
                "precision": round(float(p_c.mean()), 6),
                "recall": round(float(r_c.mean()), 6),
                "mAP50": round(float(ap50_c.mean()), 6),
                "mAP50-95": round(float(ap_c.mean()), 6),
                "wAP50": (buckets.get("weighted") or {}).get("mAP50"),
                "wAP50-95": (buckets.get("weighted") or {}).get("mAP50-95"),
                "buckets": buckets,
            }
        if len(sp_stats.get("tp", [])) == n_imgs:
            stp = np.concatenate([sp_stats["tp"][i] for i in indices], axis=0)
            sconf = np.concatenate([sp_stats["conf"][i] for i in indices], axis=0)
            spcls = np.concatenate([sp_stats["pred_cls"][i] for i in indices], axis=0)
            stcls = np.concatenate([sp_stats["target_cls"][i] for i in indices], axis=0)
            if len(stcls) > 0:
                sres = ap_per_class(stp, sconf, spcls, stcls, plot=False)
                sp_p, sp_r, sp_ap_mat, sp_idx = sres[2], sres[3], sres[5], sres[6]
                sp_ap50 = sp_ap_mat[:, 0]
                sp_ap = sp_ap_mat.mean(1)
                sp_nt = np.bincount(stcls.astype(int), minlength=max(int(stcls.max()) + 1, 431))
                sp_weights = np.array([sp_nt[int(c)] for c in sp_idx], dtype=np.float64)
                wsum = max(float(sp_weights.sum()), 1.0)
                out["species_431"] = {
                    "targets": int(len(stcls)),
                    "classes": int(len(sp_idx)),
                    "precision": round(float(sp_p.mean()), 6),
                    "recall": round(float(sp_r.mean()), 6),
                    "mAP50": round(float(sp_ap50.mean()), 6),
                    "mAP50-95": round(float(sp_ap.mean()), 6),
                    "wAP50": round(float((sp_ap50 * sp_weights).sum() / wsum), 6),
                    "wAP50-95": round(float((sp_ap * sp_weights).sum() / wsum), 6),
                }
        if len(attr_counts_per_img) == n_imgs:
            gc_ok = sum(attr_counts_per_img[i][0] for i in indices)
            gc_tot = sum(attr_counts_per_img[i][1] for i in indices)
            ac_ok = sum(attr_counts_per_img[i][2] for i in indices)
            ac_tot = sum(attr_counts_per_img[i][3] for i in indices)
            out["attributes_at_025"] = {
                "gender_correct": int(gc_ok),
                "gender_labeled": int(gc_tot),
                "gender_acc": round(gc_ok / gc_tot, 6) if gc_tot else None,
                "age_correct": int(ac_ok),
                "age_labeled": int(ac_tot),
                "age_acc": round(ac_ok / ac_tot, 6) if ac_tot else None,
            }
        return out

    arch_idx = [i for i, flag in enumerate(im_is_archive) if flag]
    leg_idx = [i for i, flag in enumerate(im_is_archive) if not flag]
    return {
        "archive": _eval_subset(arch_idx),
        "legacy": _eval_subset(leg_idx),
    }


install_attr_criterion_hook()
