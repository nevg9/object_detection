#!/usr/bin/env python3
"""V3 Attribute-decoupled multi-head YOLO detection with Species-Conditioned FiLM & Free Bias.

Upgrades over V2:
1. Species-Conditioned FiLM Attribute Head (c_attr=128):
   - Reuses detached species stem features via 1x1 residual projection into gender & age trunks.
   - Projects detached species probabilities p_sp (431) -> shared species embedding e_sp (64).
   - Generates per-channel FiLM modulation (gamma, beta) for gender & age trunks (zero-init for
     exact identity start), allowing the network to learn species-specific sexual dimorphism
     (antlers vs plumage vs tusks) and species-specific observability end-to-end with zero
     handcrafted prior tables.
2. Quality-Weighted Attribute Loss:
   - Weights gender/age direction CE and observability BCE by TAL alignment scores so attribute
     supervision concentrates on clean, high-IoU foreground anchors.
3. Free Bias Training:
   - Supports standard Ultralytics bias_init() and unconstrained native AdamW (eps=1e-8, no clamp)
     so species classification biases are optimized freely alongside all other parameters.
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


class AttrDetect(Detect):
    """Multi-head YOLO detection layer: Box (DFL) + Species (431) + FiLM Species-Conditioned Gender & Age."""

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
    ):
        # Build cv2 (box) and cv3 (species) using Detect.__init__ with nc=nc_sp
        super().__init__(nc=nc_sp, reg_max=reg_max, end2end=False, ch=ch)
        self.nc = int(nc)
        self.nc_sp = int(nc_sp)
        self.no = self.nc + self.reg_max * 4
        self.use_film = bool(use_film)
        self.c_attr = int(c_attr)
        self.sp_emb_dim = int(sp_emb_dim)

        c3 = max(ch[0], min(self.nc_sp, 100)) if ch else 256

        if self.use_film:
            # Shared high-capacity 128ch fine-grained attribute trunk + detached species stem residual fusion
            # (halves activation VRAM vs dual trunks while doubling visual supervision from gender + age).
            self.cv3_attr_stem = nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, self.c_attr, 1)),
                    nn.Sequential(DWConv(self.c_attr, self.c_attr, 3), Conv(self.c_attr, self.c_attr, 1)),
                )
                for x in ch
            )
            self.sp_proj_attr = nn.ModuleList(Conv(c3, self.c_attr, 1) for _ in ch)

            # Shared species probability -> embedding -> dedicated FiLM (gamma, beta) per attribute
            self.sp_emb_proj = nn.Sequential(
                nn.Conv1d(self.nc_sp, self.sp_emb_dim, 1, bias=False),
                nn.SiLU(inplace=True),
            )
            self.gender_film = nn.Conv1d(self.sp_emb_dim, 2 * self.c_attr, 1)
            self.age_film = nn.Conv1d(self.sp_emb_dim, 2 * self.c_attr, 1)
            self.gender_out = nn.Conv1d(self.c_attr, 3, 1)  # [gender_known, male, female]
            self.age_out = nn.Conv1d(self.c_attr, 4, 1)     # [age_known, adult, subadult, juvenile]

            # Zero-init FiLM generators so step 0 starts at exact identity modulation (gamma=0, beta=0)
            nn.init.zeros_(self.gender_film.weight)
            nn.init.zeros_(self.gender_film.bias)
            nn.init.zeros_(self.age_film.weight)
            nn.init.zeros_(self.age_film.bias)
        else:
            # Backward-compatible V2 simple attribute branches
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

    def forward_head(
        self, x: list[torch.Tensor], box_head: nn.Module | None = None, cls_head: nn.Module | None = None
    ) -> dict[str, torch.Tensor]:
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)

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

            # Species-conditioned FiLM modulation (detached p_sp keeps species head clean)
            p_sp_det = scores.detach().sigmoid()
            e_sp = self.sp_emb_proj(p_sp_det)  # (B, sp_emb_dim, N)

            g_gamma, g_beta = self.gender_film(e_sp).chunk(2, dim=1)
            a_gamma, a_beta = self.age_film(e_sp).chunk(2, dim=1)

            gender = self.gender_out((1.0 + g_gamma) * h_all + g_beta)  # (B, 3, N)
            age = self.age_out((1.0 + a_gamma) * h_all + a_beta)        # (B, 4, N)
        else:
            scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc_sp, -1) for i in range(self.nl)], dim=-1)
            gender = torch.cat([self.cv3_gender[i](x[i]).view(bs, 3, -1) for i in range(self.nl)], dim=-1)
            age = torch.cat([self.cv3_age[i](x[i]).view(bs, 4, -1) for i in range(self.nl)], dim=-1)

        return {"boxes": boxes, "scores": scores, "gender": gender, "age": age, "feats": x}

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)

        # Compute 12-combo (3 gender x 4 age) normalization in float32 using tiny (431, 12) matrix.
        p_sp = x["scores"].float().sigmoid()  # (B, nc_sp, N)

        g_raw = x["gender"].float()
        pk_g = g_raw[:, 0:1].sigmoid()
        p_mf = g_raw[:, 1:3].softmax(dim=1)
        p_g = torch.cat((1.0 - pk_g, pk_g * p_mf), dim=1)  # (B, 3, N): [unk, male, female]

        a_raw = x["age"].float()
        pk_a = a_raw[:, 0:1].sigmoid()
        p_asj = a_raw[:, 1:4].softmax(dim=1)
        p_a = torch.cat((1.0 - pk_a, pk_a * p_asj), dim=1)  # (B, 4, N): [unk, adult, subadult, juv]

        ga = (p_g.unsqueeze(2) * p_a.unsqueeze(1)).flatten(1, 2)  # (B, 12, N)
        denom = torch.einsum("sk,bkn->bsn", self.sp_valid_ga.float(), ga).clamp_(min=1e-6)  # (B, 431, N)
        p_sp_norm = (p_sp / denom).to(dbox.dtype)
        ga_out = ga.to(dbox.dtype)
        p_1283 = p_sp_norm[:, self.cls_to_sp] * ga_out[:, self.cls_to_ga]
        return torch.cat((dbox, p_1283), dim=1)

    def bias_init(self):
        """Standard Ultralytics Detect bias_init scaled to nc_sp=431 (lets all biases train freely)."""
        for i, (a, b) in enumerate(zip(self.cv2, self.cv3)):
            a[-1].bias.data[:] = 2.0
            stride_val = float(self.stride[i]) if float(self.stride[i]) > 0 else float(8 * (2**i))
            b[-1].bias.data[: self.nc_sp] = math.log(5.0 / self.nc_sp / (640.0 / stride_val) ** 2)
        if getattr(self, "use_film", False):
            self.gender_out.bias.data.zero_()
            self.age_out.bias.data.zero_()
        else:
            for g_head in self.cv3_gender:
                g_head[-1].bias.data.zero_()
            for a_head in self.cv3_age:
                a_head[-1].bias.data.zero_()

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
            if getattr(self, "use_film", False):
                self.gender_out.bias.data.zero_()
                self.age_out.bias.data.zero_()
            else:
                for g_head in self.cv3_gender:
                    g_head[-1].bias.data.zero_()
                for a_head in self.cv3_age:
                    a_head[-1].bias.data.zero_()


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
        self.attr_gender_gain = float(getattr(self.hyp, "cls_gender", 0.15))
        self.attr_age_gain = float(getattr(self.hyp, "cls_age", 0.15))
        self.known_weight = 0.4 if getattr(m, "use_film", False) else 0.3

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
        pred_gender = preds["gender"].permute(0, 2, 1).contiguous()
        pred_age = preds["age"].permute(0, 2, 1).contiguous()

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

        # 3. Quality-weighted conditional masked attribute loss (always touch both heads for DDP safety)
        attr_loss = (pred_gender.sum() + pred_age.sum()) * 0.0
        if fg_mask.any():
            b_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(fg_mask)[fg_mask]
            gt_idx = target_gt_idx[fg_mask].long()
            fg_sp = gt_sp[b_idx, gt_idx]
            fg_g = gt_g[b_idx, gt_idx]
            fg_a = gt_a[b_idx, gt_idx]
            fg_q = target_scores[fg_mask].sum(dim=-1).float().detach()  # TAL IoU-alignment quality
            pg_fg = pred_gender[fg_mask].float()  # (N_fg, 3)
            pa_fg = pred_age[fg_mask].float()     # (N_fg, 4)

            # Gender direction CE: ONLY on boxes labeled male(1) or female(2), weighted by TAL quality
            mg = fg_g > 0
            if mg.any():
                ce_g = F.cross_entropy(pg_fg[mg, 1:3], fg_g[mg] - 1, reduction="none")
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
                ce_a = F.cross_entropy(pa_fg[ma, 1:4], fg_a[ma] - 1, reduction="none")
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
) -> dict[str, Any]:
    """Replace Detect head in-place with AttrDetect while preserving pretrained box & cls stem weights."""
    install_attr_criterion_hook()
    old_head = model.model[-1]
    if isinstance(old_head, AttrDetect):
        return {
            "nc": old_head.nc,
            "nc_sp": old_head.nc_sp,
            "use_film": getattr(old_head, "use_film", False),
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
    )
    new_head.i = old_head.i
    new_head.f = old_head.f
    new_head.type = "pbiomon_attr_head.AttrDetect"
    new_head.stride = old_head.stride.clone()
    new_head.inplace = getattr(old_head, "inplace", True)

    with torch.no_grad():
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
        if use_film:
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
        "c_attr": int(c_attr),
        "sp_emb_dim": int(sp_emb_dim),
        "free_bias": bool(free_bias),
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
    """Optional protected AdamW (used only when protected_adamw=True; V3 uses standard free AdamW)."""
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
