#!/usr/bin/env python3
"""Stage-2 fine-grained multi-task wildlife classifier for Pbiomon two-stage cascade.

Supports DINOv2 (with registers / standard via transformers) and ConvNeXt (via torchvision),
fused with 5-d box geometric + IR-modality priors, a Cosine Logit-Adjusted Species+BG (432-way)
head, and V4-style bounded FiLM Age -> Gender decoupled attribute heads.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pbiomon_attr_head import _decode_age_probs, _decode_gender_probs, build_attribute_schema
from pbiomon_crop_utils import META_DIM


SUPPORTED_BACKBONES = (
    "dinov2-reg-base",
    "dinov2-base",
    "convnext-base",
    "convnext-small",
    "resnet18-tiny",  # lightweight test/smoke backbone
)


class _BackboneWrapper(nn.Module):
    """Unified visual feature extractor returning pooled (B, feat_dim) representations."""

    def __init__(self, backbone_name: str, pretrained: bool = True, cache_dir: str | None = None):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name in ("dinov2-reg-base", "dinov2-base"):
            if backbone_name == "dinov2-reg-base":
                from transformers.models.dinov2_with_registers.configuration_dinov2_with_registers import (
                    Dinov2WithRegistersConfig as _CfgCls,
                )
                from transformers.models.dinov2_with_registers.modeling_dinov2_with_registers import (
                    Dinov2WithRegistersModel as _ModelCls,
                )
                repo = "facebook/dinov2-with-registers-base"
            else:
                from transformers.models.dinov2.configuration_dinov2 import Dinov2Config as _CfgCls
                from transformers.models.dinov2.modeling_dinov2 import Dinov2Model as _ModelCls
                repo = "facebook/dinov2-base"

            if pretrained:
                self.net = _ModelCls.from_pretrained(repo, cache_dir=cache_dir)
            elif cache_dir:
                cfg = _CfgCls.from_pretrained(repo, cache_dir=cache_dir)
                self.net = _ModelCls(cfg)
            else:
                cfg = _CfgCls(
                    hidden_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=256,
                )
                self.net = _ModelCls(cfg)
            self.num_registers = int(getattr(self.net.config, "num_register_tokens", 0))
            self.feat_dim = int(self.net.config.hidden_size) * 2  # CLS + mean patch tokens
            self.kind = "dinov2"
        elif backbone_name in ("convnext-base", "convnext-small"):
            import torchvision.models as tvm

            if backbone_name == "convnext-base":
                weights = tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
                m = tvm.convnext_base(weights=weights)
            else:
                weights = tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
                m = tvm.convnext_small(weights=weights)
            self.net = m.features
            self.norm = m.classifier[0]  # LayerNorm2d
            self.feat_dim = int(m.classifier[2].in_features)
            self.kind = "convnext"
        elif backbone_name == "resnet18-tiny":
            import torchvision.models as tvm

            m = tvm.resnet18(weights=None)
            self.net = nn.Sequential(*list(m.children())[:-1])
            self.feat_dim = 512
            self.kind = "resnet"
        else:
            raise ValueError(f"Unsupported Stage-2 backbone: {backbone_name!r}; expected one of {SUPPORTED_BACKBONES}")

    def forward(self, x: torch.Tensor, *, patch_std: bool = False) -> torch.Tensor:
        if patch_std and self.kind != "dinov2":
            raise ValueError("Patch statistics require a DINOv2 backbone")
        if self.kind == "dinov2":
            out = self.net(pixel_values=x)
            tokens = out.last_hidden_state  # (B, 1 + reg + N_patches, D)
            cls_tok = tokens[:, 0]
            patch_start = 1 + self.num_registers
            patches = tokens[:, patch_start:]
            pooled = [cls_tok, patches.mean(dim=1)]
            if patch_std:
                # Local variation across image patches. Never include CLS or register tokens.
                pooled.append(patches.float().std(dim=1, unbiased=False).to(tokens.dtype))
            return torch.cat(pooled, dim=-1)
        if self.kind == "convnext":
            feat = self.net(x)
            pooled = feat.mean(dim=(-2, -1), keepdim=True)
            return self.norm(pooled).flatten(1)
        return self.net(x).flatten(1)


class Stage2CascadeClassifier(nn.Module):
    """Multi-task Stage-2 classifier: 431 species + 1 BG reject + FiLM Age -> Gender."""

    def __init__(
        self,
        schema: dict[str, Any],
        *,
        backbone_name: str = "dinov2-reg-base",
        pretrained: bool = True,
        cache_dir: str | None = None,
        embed_dim: int = 512,
        sp_emb_dim: int = 64,
        meta_dim: int = 32,
        dropout: float = 0.15,
        sp_temp: float = 0.5,
        cosine_scale_init: float = 16.0,
        num_extra_classes: int = 1,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.nc = int(schema["nc"])
        self.nc_sp = int(schema["nc_sp"])
        self.num_extra_classes = max(1, int(num_extra_classes))
        self.bg_class_id = self.nc_sp  # 431 -> background / false-positive reject class
        self.person_class_id = (self.nc_sp + 1) if self.num_extra_classes >= 2 else None  # 432 -> person
        self.embed_dim = int(embed_dim)
        self.sp_emb_dim = int(sp_emb_dim)
        self.sp_temp = float(sp_temp)
        self.dropout_p = float(dropout)

        self.backbone = _BackboneWrapper(backbone_name, pretrained=pretrained, cache_dir=cache_dir)
        vis_dim = self.backbone.feat_dim

        self.meta_mlp = nn.Sequential(
            nn.LayerNorm(META_DIM),
            nn.Linear(META_DIM, meta_dim),
            nn.SiLU(inplace=True),
        )
        self.shared_proj = nn.Sequential(
            nn.LayerNorm(vis_dim + meta_dim),
            nn.Linear(vis_dim + meta_dim, embed_dim),
            nn.SiLU(inplace=True),
        )

        # Cosine Species + Extra (BG / optional Person) classifier
        self.sp_weight = nn.Parameter(torch.empty(self.nc_sp + self.num_extra_classes, embed_dim))
        nn.init.normal_(self.sp_weight, 0.0, 0.02)
        self.sp_bias = nn.Parameter(torch.zeros(self.nc_sp + self.num_extra_classes))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(float(cosine_scale_init)), dtype=torch.float32))

        # Normalized species distribution -> conditioning embedding
        self.sp_emb_proj = nn.Sequential(
            nn.Linear(self.nc_sp, sp_emb_dim, bias=False),
            nn.SiLU(inplace=True),
        )

        # Age head (bounded FiLM conditioned on species embedding)
        self.age_norm = nn.LayerNorm(embed_dim)
        self.age_film = nn.Linear(sp_emb_dim, 2 * embed_dim)
        self.age_mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU(inplace=True))
        self.age_out = nn.Linear(embed_dim, 4)

        # Gender head (bounded FiLM conditioned on species embedding + detached 4-way predicted age)
        self.gender_norm = nn.LayerNorm(embed_dim)
        self.gender_film = nn.Linear(sp_emb_dim + 4, 2 * embed_dim)
        self.gender_mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.SiLU(inplace=True))
        self.gender_out = nn.Linear(embed_dim, 3)

        # Calm/identity FiLM initialization
        for layer in (self.age_film, self.gender_film):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for mlp in (self.age_mlp, self.gender_mlp):
            nn.init.normal_(mlp[0].weight, 0.0, 0.01)
            nn.init.zeros_(mlp[0].bias)
        nn.init.normal_(self.age_out.weight, 0.0, 0.01)
        nn.init.zeros_(self.age_out.bias)
        nn.init.normal_(self.gender_out.weight, 0.0, 0.01)
        nn.init.zeros_(self.gender_out.bias)

        # Schema buffers for exact-1283 composition
        cls_to_sp = torch.tensor(schema["cls_to_sp"], dtype=torch.long)
        cls_to_g = torch.tensor(schema["cls_to_g"], dtype=torch.long)
        cls_to_a = torch.tensor(schema["cls_to_a"], dtype=torch.long)
        cls_to_ga = cls_to_g * 4 + cls_to_a
        sp_valid_ga = torch.zeros((self.nc_sp, 12), dtype=torch.float32)
        sp_valid_ga[cls_to_sp, cls_to_ga] = 1.0

        self.register_buffer("cls_to_sp", cls_to_sp)
        self.register_buffer("cls_to_g", cls_to_g)
        self.register_buffer("cls_to_a", cls_to_a)
        self.register_buffer("cls_to_ga", cls_to_ga)
        self.register_buffer("sp_valid_ga", sp_valid_ga)
        self.register_buffer("sp_has_gender", torch.tensor(schema["sp_has_gender"], dtype=torch.bool))
        self.register_buffer("sp_has_age", torch.tensor(schema["sp_has_age"], dtype=torch.bool))
        self.register_buffer("age_dir_weights", torch.ones(3, dtype=torch.float32))
        self.register_buffer("sp_log_prior", torch.zeros(self.nc_sp + self.num_extra_classes, dtype=torch.float32))

    def set_priors(self, sp_counts: dict[str, int], age_dir_weights: list[float] | tuple[float, ...]) -> None:
        counts = torch.tensor([max(float(sp_counts.get(str(i), 0)), 1.0) for i in range(self.nc_sp)], dtype=torch.float32)
        probs = counts / counts.sum().clamp(min=1.0)
        log_p = torch.zeros(self.nc_sp + self.num_extra_classes, dtype=torch.float32)
        log_p[: self.nc_sp] = torch.log(probs.clamp(min=1e-7))
        # Center species log-prior to zero mean so BG/Person logit baselines are unaffected by logit adjustment
        log_p[: self.nc_sp] -= log_p[: self.nc_sp].mean()
        self.sp_log_prior.copy_(log_p)
        self.age_dir_weights.copy_(torch.tensor(age_dir_weights, dtype=torch.float32))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, p in self.backbone.named_parameters():
            # DINOv2 pretraining mask_token is unused during standard supervised forward (DDP safe).
            if "mask_token" in name:
                p.requires_grad = False
            else:
                p.requires_grad = bool(trainable)

    def forward(self, images: torch.Tensor, meta: torch.Tensor, *,
                return_features: bool = False, patch_std: bool = False) -> dict[str, torch.Tensor]:
        vis = self.backbone(images, patch_std=True) if patch_std else self.backbone(images)
        m_emb = self.meta_mlp(meta.to(dtype=vis.dtype))
        # The auxiliary feature is only for the complete-label head. Preserve the
        # original species, attributes, and background/person branches exactly.
        base = vis[:, :self.backbone.feat_dim] if patch_std else vis
        h = self.shared_proj(torch.cat((base, m_emb), dim=-1))

        h_sp = F.dropout(h, p=self.dropout_p, training=self.training)
        scale = self.logit_scale.exp().clamp(4.0, 40.0).to(dtype=h_sp.dtype)
        sp_logits = scale * F.linear(F.normalize(h_sp, dim=-1), F.normalize(self.sp_weight, dim=-1)) + self.sp_bias

        # Species conditioning (exclude BG logit)
        sp_only = sp_logits[:, : self.nc_sp].detach().float()
        p_sp_cond = F.softmax(sp_only / self.sp_temp, dim=-1).to(dtype=h.dtype)
        e_sp = self.sp_emb_proj(p_sp_cond)

        a_gamma, a_beta = self.age_film(e_sp).chunk(2, dim=-1)
        a_mod = (1.0 + 0.5 * torch.tanh(a_gamma)) * self.age_norm(h) + a_beta
        a_feat = F.dropout(a_mod + self.age_mlp(a_mod), p=self.dropout_p, training=self.training)
        age_logits = self.age_out(a_feat)

        p_age_det = _decode_age_probs(age_logits.detach(), dim=-1).to(dtype=e_sp.dtype)
        e_ga = torch.cat((e_sp, p_age_det), dim=-1)
        g_gamma, g_beta = self.gender_film(e_ga).chunk(2, dim=-1)
        g_mod = (1.0 + 0.5 * torch.tanh(g_gamma)) * self.gender_norm(h) + g_beta
        g_feat = F.dropout(g_mod + self.gender_mlp(g_mod), p=self.dropout_p, training=self.training)
        gender_logits = self.gender_out(g_feat)

        output = {
            "sp_logits": sp_logits,          # (B, nc_sp + 1)
            "age_logits": age_logits,        # (B, 4)
            "gender_logits": gender_logits,  # (B, 3)
        }
        if return_features:
            output["features"] = vis
        return output

    @torch.no_grad()
    def predict_probs(self, images: torch.Tensor, meta: torch.Tensor, temp: float = 1.0, *,
                      return_features: bool = False, patch_std: bool = False) -> dict[str, torch.Tensor]:
        out = self.forward(images, meta, return_features=return_features, patch_std=patch_std)
        sp_raw = out["sp_logits"].float() / max(float(temp), 1e-4)
        p_all = F.softmax(sp_raw, dim=-1)
        p_bg = p_all[:, self.bg_class_id]
        p_sp_cond = F.softmax(sp_raw[:, : self.nc_sp], dim=-1)
        p_g = _decode_gender_probs(out["gender_logits"], dim=-1)
        p_a = _decode_age_probs(out["age_logits"], dim=-1)
        res = {
            "p_bg": p_bg,            # (B,)
            "p_species": p_sp_cond,  # (B, 431), sums to 1 over species
            "p_gender": p_g,         # (B, 3)
            "p_age": p_a,            # (B, 4)
        }
        if self.person_class_id is not None:
            res["p_person"] = p_all[:, self.person_class_id]
        if return_features:
            res["features"] = out["features"]
        return res

    def compose_exact_1283(
        self,
        p_species: torch.Tensor,
        p_gender: torch.Tensor,
        p_age: torch.Tensor,
    ) -> torch.Tensor:
        """Compose (B, 1283) exact probabilities from decoupled species/gender/age probabilities."""
        ga = (p_gender.unsqueeze(2) * p_age.unsqueeze(1)).flatten(1, 2)  # (B, 12)
        denom = torch.einsum("sk,bk->bs", self.sp_valid_ga.to(p_species.device, dtype=p_species.dtype), ga).clamp_(min=1e-6)
        p_sp_norm = p_species / denom
        return p_sp_norm[:, self.cls_to_sp] * ga[:, self.cls_to_ga]


def _log_attribute_probs(logits: torch.Tensor) -> torch.Tensor:
    """Log probabilities of [unknown, known class 1, ...], stable even in the tails."""
    known = logits[:, :1]
    return torch.cat((F.logsigmoid(-known), F.logsigmoid(known) + F.log_softmax(logits[:, 1:], dim=1)), dim=1)


def exact_label_nll(sp_logits, gender_logits, age_logits, sp, g, a, valid_ga, supervised_ga):
    """NLL of the normalized legal tuple, conditional on the crop being an animal."""
    ga = 4 * g + a
    keep = supervised_ga[sp, ga]
    if not keep.any():
        return sp_logits.sum() * 0.0
    sp, ga = sp[keep], ga[keep]
    gender = _log_attribute_probs(gender_logits[keep])
    age = _log_attribute_probs(age_logits[keep])
    joint = (gender[:, :, None] + age[:, None, :]).flatten(1)
    legal = joint.masked_fill(~valid_ga[sp].bool(), -torch.inf)
    log_ga = F.log_softmax(legal, dim=1).gather(1, ga[:, None])
    log_sp = F.log_softmax(sp_logits[keep, :valid_ga.shape[0]], dim=1).gather(1, sp[:, None])
    return -(log_sp + log_ga).mean()


class Stage2MultiTaskLoss(nn.Module):
    """Logit-adjusted Species+BG CE + masked Gender/Age attribute loss."""

    def __init__(
        self,
        model: Stage2CascadeClassifier,
        *,
        logit_adj_tau: float = 0.5,
        label_smoothing: float = 0.05,
        gender_weight: float = 0.5,
        age_weight: float = 0.5,
        known_weight: float = 0.35,
        gender_known_weight: float | None = None,
        age_known_weight: float | None = None,
        joint_weight: float = 0.0,
        annotated_classes: list[bool] | None = None,
    ):
        super().__init__()
        self.model = model
        self.logit_adj_tau = float(logit_adj_tau)
        self.label_smoothing = float(label_smoothing)
        self.gender_weight = float(gender_weight)
        self.age_weight = float(age_weight)
        self.gender_known_weight = float(known_weight if gender_known_weight is None else gender_known_weight)
        self.age_known_weight = float(known_weight if age_known_weight is None else age_known_weight)
        self.joint_weight = float(joint_weight)
        if any(not math.isfinite(v) or v < 0 for v in
               (self.gender_known_weight, self.age_known_weight, self.joint_weight)):
            raise ValueError("Attribute and joint loss weights must be finite and nonnegative")
        if self.joint_weight:
            if annotated_classes is None or len(annotated_classes) != len(model.cls_to_sp):
                raise ValueError("Joint loss requires an explicit annotation mask for every class")
            mask = torch.zeros_like(model.sp_valid_ga, dtype=torch.bool)
            mask[model.cls_to_sp, model.cls_to_ga] = torch.as_tensor(
                annotated_classes, dtype=torch.bool, device=mask.device
            )
            self.register_buffer("supervised_ga", mask, persistent=False)

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        target_sp: torch.Tensor,
        target_g: torch.Tensor,
        target_a: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        sp_logits = preds["sp_logits"].float()
        age_logits = preds["age_logits"].float()
        gender_logits = preds["gender_logits"].float()

        # Always touch attribute heads with 0.0 so DDP find_unused_parameters=False stays safe on all-BG batches
        zero_touch = (age_logits.sum() + gender_logits.sum()) * 0.0

        # 1. Species + BG loss (with optional training-time Logit Adjustment on species logits)
        adj_logits = sp_logits
        if self.logit_adj_tau > 0.0:
            adj_logits = sp_logits + self.logit_adj_tau * self.model.sp_log_prior.to(sp_logits.device)
        loss_sp = F.cross_entropy(adj_logits, target_sp, label_smoothing=self.label_smoothing)

        pos_mask = target_sp < self.model.nc_sp
        loss_g = torch.zeros((), device=sp_logits.device, dtype=torch.float32)
        loss_a = torch.zeros((), device=sp_logits.device, dtype=torch.float32)
        loss_joint = sp_logits.new_zeros(())

        if pos_mask.any():
            pos_sp = target_sp[pos_mask]
            pos_g = target_g[pos_mask]
            pos_a = target_a[pos_mask]
            pg = gender_logits[pos_mask]
            pa = age_logits[pos_mask]

            mg = pos_g > 0
            if mg.any():
                loss_g = loss_g + F.cross_entropy(
                    pg[mg, 1:3], pos_g[mg] - 1, label_smoothing=self.label_smoothing
                )
            mgk = self.model.sp_has_gender.to(sp_logits.device)[pos_sp]
            if mgk.any():
                loss_g = loss_g + self.gender_known_weight * F.binary_cross_entropy_with_logits(
                    pg[mgk, 0], (pos_g[mgk] > 0).float()
                )

            ma = pos_a > 0
            if ma.any():
                age_w = self.model.age_dir_weights.to(sp_logits.device)
                loss_a = loss_a + F.cross_entropy(
                    pa[ma, 1:4], pos_a[ma] - 1, weight=age_w, label_smoothing=self.label_smoothing
                )
            mak = self.model.sp_has_age.to(sp_logits.device)[pos_sp]
            if mak.any():
                loss_a = loss_a + self.age_known_weight * F.binary_cross_entropy_with_logits(
                    pa[mak, 0], (pos_a[mak] > 0).float()
                )

            if self.joint_weight:
                loss_joint = exact_label_nll(
                    sp_logits[pos_mask], pg, pa, pos_sp, pos_g, pos_a,
                    self.model.sp_valid_ga, self.supervised_ga,
                )

        total = loss_sp + self.gender_weight * loss_g + self.age_weight * loss_a + zero_touch
        if self.joint_weight:
            total = total + self.joint_weight * loss_joint
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_sp": float(loss_sp.detach().item()),
            "loss_g": float(loss_g.detach().item()),
            "loss_a": float(loss_a.detach().item()),
            "loss_joint": float(loss_joint.detach().item()),
        }
        return total, metrics


def build_stage2_from_registry(registry: list[dict[str, Any]], **kwargs) -> Stage2CascadeClassifier:
    schema = build_attribute_schema(registry)
    return Stage2CascadeClassifier(schema, **kwargs)
