#!/usr/bin/env python3
"""Replay held-out scores for a train-only exact classifier. No training in this process."""

import argparse
import json
from pathlib import Path

import numpy as np

from pbiomon_attr_head import build_attribute_schema
from pbiomon_cascade_v2_joint_eval import attach_archive_origins, evaluate_animal_domain
from pbiomon_crop_utils import read_jsonl_gz
from pbiomon_stage2_ablation import SCORE, decide, summary
from pbiomon_stage2_probe import add_neighbors, calibrate_head, exact_logits
from pbiomon_train import checksum, write_json


def restore_cache(args, report, rows):
    keys = [(i, j) for i, row in enumerate(rows) for j in range(len(row["proposals"]))]
    checkpoint = checksum(Path(report["stage2_ckpt"]))
    with np.load(args.reference / "archive.npz", allow_pickle=False) as cache:
        if (not np.array_equal(cache["indices"], keys)
                or str(cache["proposals_sha256"]) != checksum(args.archive_proposals)
                or str(cache["registry_sha256"]) != checksum(args.frozen / "classes.json")
                or str(cache["checkpoint_sha256"]) != checkpoint or report.get("exact_head")):
            raise ValueError("Archive cache and reference differ")
        arrays = [cache[name] for name in ("bg", "person", "species", "gender", "age")]
        if any(len(x) != len(keys) or not np.isfinite(x).all() for x in arrays):
            raise ValueError("Incomplete or invalid Archive probabilities")
        scores = dict(zip(keys, zip(*arrays)))
        logits = exact_logits(args.work / "head.pt", cache["features"], keys, checkpoint, args.frozen,
                              predictions=scores)
    return scores, logits


def replay(args):
    ref = json.loads((args.reference / "joint.json").read_bytes())
    schema = build_attribute_schema(json.loads((args.frozen / "classes.json").read_bytes()))
    counts = json.loads((args.frozen / "class-counts.json").read_bytes())["train"]["images"]
    rows = read_jsonl_gz(args.archive_proposals)
    attach_archive_origins(args.frozen, rows)
    scores, logits = restore_cache(args, ref, rows)
    head = args.work / "head.pt"
    result = {}
    for weight in [0., *args.weights]:
        # The background and person probabilities used for routing always stay fixed.
        report = {k: v for k, v in ref.items() if not k.startswith("archive_animal_")}
        if weight:
            report["exact_head"] = dict(path=str(head), sha256=checksum(head), weight=weight,
                                        prior_power=args.head_prior_power, species_weight=args.head_species_weight,
                                        support=args.head_support)
            if args.train_features:
                report["exact_head"].update(neighbor_weight=args.neighbor_weight, neighbor_prior=args.neighbor_prior,
                                            train_features=str(args.train_features))
        evaluate_animal_domain(report, rows, scores, schema, counts, ref["scoring"],
                               logits=logits if weight else None, weight=weight)
        if not weight:
            if report != ref:
                raise ValueError("Cached base predictions did not reproduce the original report")
            logits, scores = calibrate_head(head, args.frozen, logits, scores, schema, ref["scoring"],
                                             args.head_prior_power, args.head_species_weight, args.head_support)
            if args.train_features:
                with np.load(args.reference / "archive.npz", allow_pickle=False) as cache:
                    logits = add_neighbors(head, args.train_features, args.frozen, cache["features"], list(scores),
                                           logits, scores, schema, ref["scoring"], args.neighbor_weight,
                                           args.neighbor_prior)
        else:
            write_json(args.work / f"joint-{weight}.json", report)
        if args.smoke:
            print(weight, report["archive_animal_alpha100_ungated"]["exact_1283"]["mAP50"])
            continue
        if report["scoring"] != SCORE:
            raise ValueError("Unexpected reference scoring")
        metrics = summary(report)
        screening = decide(metrics, {args.reference.name: summary(ref)}) if weight else None
        result[str(weight)] = dict(scores=metrics, screening=screening)
        print(f"exact head weight={weight} exact50={metrics['exact50']:.6f}", flush=True)
    if not args.smoke:
        write_json(args.work / "assessment.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "archive-proposals", "reference", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[.25, .5])
    parser.add_argument("--head-prior-power", type=float, default=0.)
    parser.add_argument("--head-species-weight", type=float, default=0.)
    parser.add_argument("--head-support", type=float, default=0.)
    parser.add_argument("--train-features", type=Path)
    parser.add_argument("--neighbor-weight", type=float, default=0.)
    parser.add_argument("--neighbor-prior", choices=["age", "exact", "mixed"])
    parser.add_argument("--smoke", action="store_true", help="Small fixture only, writes no selection result")
    args = parser.parse_args()
    if any(not 0 < w <= 1 for w in args.weights):
        parser.error("Weights must be in (0, 1]")
    if bool(args.train_features) != bool(args.neighbor_weight) or (args.neighbor_prior and not args.train_features):
        parser.error("Supply --train-features together with --neighbor-weight")
    replay(args)


if __name__ == "__main__":
    main()
