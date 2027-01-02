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
        out = model.predict_probs(crops, metadata, return_features=True)
    with torch.amp.autocast(crops.device.type, enabled=False):
        sp, exact = head(out.pop("features"), out["p_species"], out["p_gender"], out["p_age"], detection)
    out["p_species"] = sp
    out["exact_scores"] = exact
    return out


def export(head_path, checkpoint, frozen, dest):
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
    schema = build_attribute_schema(json.loads((frozen / "classes.json").read_bytes()))
    counts = json.loads((frozen / "class-counts.json").read_bytes())["train"]
    prior = torch.as_tensor(species_prior_weights(schema, counts["images"], .5))
    boxes = torch.tensor([counts["boxes"].get(str(i), 0) for i in range(len(state["counts"]))])
    module = torch.jit.script(OnlineExactHead(state, schema, boxes, prior).eval())
    with dest.open("xb") as stream:
        torch.jit.save(module, stream)
    print(f"Exported {dest} ({dest.stat().st_size} bytes), SHA256 {checksum(dest)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("head", "checkpoint", "frozen", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    options = parser.parse_args()
    export(options.head, options.checkpoint, options.frozen, options.out)
