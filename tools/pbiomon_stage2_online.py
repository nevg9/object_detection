#!/usr/bin/env python3
"""Export the calibrated v2 exact classifier. The resulting scorer uses only this batch and fixed buffers."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class OnlineExactHead(nn.Module):
    """Fuse the calibrated label head with one Stage-2 forward pass at the fixed v2 settings."""

    def __init__(self, state, schema, boxes, prior):
        super().__init__()
        self.stage2_sha256 = state["metadata"]["checkpoint_sha256"]
        self.registry_sha256 = state["metadata"]["sample"]["registry_sha256"]
        self.patch_std = bool(state["metadata"]["sample"].get("patch_std", False))
        counts = state["counts"].float()
        cap = state["metadata"]["sample"]["cap"]
        if (state["metadata"].get("task", "exact") != "exact" or cap < 1 or
                counts.shape != boxes.shape or (boxes < counts).any() or not (counts > 0).any() or
                (state["scale"] <= 0).any() or (prior <= 0).any()):
            raise ValueError("Expected a compatible complete-label head and training counts")
        species = torch.tensor(schema["cls_to_sp"], dtype=torch.long)
        self.register_buffer("species", species)
        self.register_buffer("gender", torch.tensor(schema["cls_to_g"], dtype=torch.long))
        self.register_buffer("age", torch.tensor(schema["cls_to_a"], dtype=torch.long))
        self.register_buffer("prior", prior.float())
        ns = torch.zeros_like(self.prior).scatter_add_(0, species, counts)
        self.register_buffer("species_mix", .2 * (ns / (ns + 32)).sqrt())
        self.register_buffer("trust", (counts / (counts + 32)).sqrt())
        self.register_buffer("supported", counts > 0)
        n = counts.clamp_min(1.)
        shift = .5 * (boxes.clamp_min(1.) / (n * (cap / n).sqrt().clamp_max(5.))).log()
        # Match the offline fallback for species with any missing training class.
        missing = torch.isin(species, species[counts == 0])
        self.register_buffer("weight", state["weight"].float().masked_fill(missing[:, None], 0.))
        self.register_buffer("bias", state["bias"].float().masked_fill(missing, 0.) + shift.masked_fill(counts == 0, 0.))
        self.register_buffer("center", state["center"].float())
        self.register_buffer("scale", state["scale"].float())
        if any(not torch.isfinite(buf).all() for buf in self.buffers()):
            raise ValueError("Non-finite calibration parameters")

    def _conditional_log(self, logits: torch.Tensor) -> torch.Tensor:
        idx = self.species.expand_as(logits)
        maxima = logits.new_full((len(logits), len(self.prior)), -torch.inf)
        maxima.scatter_reduce_(1, idx, logits, reduce="amax")
        centered = logits - maxima.gather(1, idx)
        mass = torch.zeros_like(maxima).scatter_add_(1, idx, centered.exp())
        return centered - mass.gather(1, idx).log()

    def forward(self, features: torch.Tensor, p_species: torch.Tensor, p_gender: torch.Tensor,
                p_age: torch.Tensor, detection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return species probabilities and final exact ranking scores, already including objectness."""
        b = features.size(0)
        if (features.dim() != 2 or features.size(1) != len(self.center) or
                p_species.shape != (b, len(self.prior)) or p_gender.shape != (b, 3) or
                p_age.shape != (b, 4) or detection.shape != (b,)):
            raise ValueError("Expected one vector and one set of scores per detection")
        x = F.normalize((features.float() - self.center) / self.scale, dim=1) * (features.size(1) ** .5)
        logits = F.linear(x, self.weight, self.bias)
        aux = logits.masked_fill(~self.supported, -torch.inf).softmax(1)
        base = p_species.float().clamp_min(1e-7) * self.prior
        base = base / base.sum(1, keepdim=True)
        aux_sp = torch.zeros_like(base).scatter_add_(1, self.species.expand_as(aux), aux)
        ratio = torch.where(aux_sp > 0., aux_sp.clamp_min(1e-15) / base, torch.ones_like(base))
        raw = base * ratio.pow(self.species_mix) / self.prior
        sp = (raw / raw.sum(1, keepdim=True)).clamp(1e-7, 1.) * self.prior
        sp = sp / sp.sum(1, keepdim=True)

        ga = (p_gender.float()[:, self.gender] * p_age.float()[:, self.age]).clamp_min(1e-12).log()
        delta = self._conditional_log(logits) - self._conditional_log(ga)
        joint = self._conditional_log(ga + .25 * self.trust * delta)
        exact = sp[:, self.species] * (.65 * joint).exp()
        return sp, detection.float().clamp(1e-6, 1.)[:, None] * exact


def load_online_head(path, checkpoint_sha256, registry_sha256, device="cpu"):
    """Check model identities once at startup, without any training data."""
    head = torch.jit.load(str(path), map_location=device).eval()
    if head.stage2_sha256 != checkpoint_sha256 or head.registry_sha256 != registry_sha256:
        raise ValueError("Online head was exported for a different model or label order")
    return head


@torch.inference_mode()
def predict_online(model, head, crops, metadata, detection):
    """Reuse the same visual features. Preserve background and person routing probabilities."""
    if model.training:
        raise ValueError("Call eval() before online prediction")
    with torch.amp.autocast("cuda", enabled=crops.is_cuda):
        out = model.predict_probs(crops, metadata, return_features=True, patch_std=getattr(head, "patch_std", False))
    with torch.amp.autocast(crops.device.type, enabled=False):
        sp, exact = head(out.pop("features"), out["p_species"], out["p_gender"], out["p_age"], detection)
    out["p_species"] = sp
    out["exact_scores"] = exact
    return out


class _CropEncoder(nn.Module):
    """Trace only the image network. All class mapping and shape checks stay scripted."""

    def __init__(self, model, patch_std):
        super().__init__()
        self.model = model
        self.patch_std = patch_std

    def forward(self, crops, metadata):
        p = self.model.predict_probs(crops, metadata, return_features=True, patch_std=self.patch_std)
        return p["features"], p["p_species"], p["p_gender"], p["p_age"], p["p_bg"], p["p_person"]


class _Stage2(nn.Module):
    def __init__(self, encoder, classifier, size, context_margin):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.image_size = int(size)
        self.context_margin = float(context_margin)
        self.stage2_sha256 = classifier.stage2_sha256
        self.registry_sha256 = classifier.registry_sha256

    def forward(self, crops: torch.Tensor, metadata: torch.Tensor,
                detection: torch.Tensor) -> dict[str, torch.Tensor]:
        n = crops.size(0)
        if (not n or crops.shape != (n, 3, self.image_size, self.image_size)
                or metadata.shape != (n, 5) or detection.shape != (n,)):
            raise ValueError("Expected a nonempty aligned batch of fixed-resolution crops, metadata and scores")
        features, sp, gender, age, bg, person = self.encoder(crops, metadata)
        pooled, exact = self.classifier(features, sp, gender, age, detection)
        return {"p_species": pooled, "exact_scores": exact, "p_gender": gender,
                "p_age": age, "p_bg": bg, "p_person": person}


@torch.no_grad()
def compile_stage2(model, head, size, context_margin):
    """One Stage-2 artifact. Validate independent batch sizes against the eager model before saving."""
    generator = torch.Generator().manual_seed(0)

    def sample(n):
        return (torch.randn(n, 3, size, size, generator=generator),
                torch.rand(n, 5, generator=generator), torch.rand(n, generator=generator))

    if model.training or model.person_class_id is None:
        raise ValueError("Expected eval mode with both person and background outputs")
    encoder = torch.jit.trace(_CropEncoder(model, getattr(head, "patch_std", False)).eval(),
                              sample(2)[:2], check_trace=False)
    module = torch.jit.script(_Stage2(encoder, head, size, context_margin).eval())
    for count in (1, 3):
        inputs = sample(count)
        ref = predict_online(model, head, *inputs)
        out = module(*inputs)
        if set(out) != set(ref):
            raise ValueError("Stage-2 bundle outputs changed")
        for key in ref:
            torch.testing.assert_close(out[key], ref[key], rtol=1e-4, atol=1e-6)
    return module


def export(head_path, checkpoint, frozen, dest, *, bundle=False, cache_dir=None):
    from pbiomon_attr_head import build_attribute_schema
    from pbiomon_cascade_eval import species_prior_weights
    from pbiomon_train import checksum

    state = torch.load(head_path, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    sample = meta["sample"]
    if (sample["split"] != "train" or sample["registry_sha256"] != checksum(frozen / "classes.json")
            or sample["train_sha256"] != checksum(frozen / "train.txt")
            or meta["checkpoint_sha256"] != checksum(checkpoint)):
        raise ValueError("Incompatible head, encoder or taxonomy")
    registry = json.loads((frozen / "classes.json").read_bytes())
    schema = build_attribute_schema(registry)
    counts = json.loads((frozen / "class-counts.json").read_bytes())["train"]
    prior = torch.as_tensor(species_prior_weights(schema, counts["images"], .5))
    boxes = torch.tensor([counts["boxes"].get(str(i), 0) for i in range(len(state["counts"]))])
    module = torch.jit.script(OnlineExactHead(state, schema, boxes, prior).eval())
    if bundle:
        from pbiomon_cascade_v2_joint_eval import load_joint_model
        model, cfg, _ = load_joint_model(checkpoint, registry, cache_dir, torch.device("cpu"))
        module = compile_stage2(model, module, cfg["imgsz"], cfg["context_margin"])
    with dest.open("xb") as stream:
        torch.jit.save(module, stream)
    print(f"Exported {dest} ({dest.stat().st_size} bytes), SHA256 {checksum(dest)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("head", "checkpoint", "frozen", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--bundle-stage2", action="store_true",
                        help="Include the image encoder and all classification branches in a single Stage-2 file")
    parser.add_argument("--cache-dir", help="Local pretrained configuration cache for the encoder")
    options = parser.parse_args()
    export(options.head, options.checkpoint, options.frozen, options.out,
           bundle=options.bundle_stage2, cache_dir=options.cache_dir)
