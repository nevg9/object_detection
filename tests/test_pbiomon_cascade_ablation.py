"""Stage-2 candidate controls, complementary scores and serial selection."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_stage2_ablation import BASE, LIMITS, SCORE, decide, run_series, summary, training_args

try:
    import cv2  # noqa: F401
    import numpy as np
    import torch
except ImportError:
    torch = None


class TestSelection(unittest.TestCase):
    @staticmethod
    def metrics(main=.28):
        return dict(exact95=main, **{name: .75 for name in LIMITS})

    def test_rollback_no_warm_start_and_single_change(self):
        launched = {}
        scores = {"v2": .28, "A": .278, "control": .281, "B": .283, "C": .285, "D": .286, "tau": .2861}

        def run(name, config, parent):
            launched[name] = config.copy()
            self.assertNotIn("--resume-from", training_args(config))
            if parent:
                changes = {k for k in config if config[k] != launched[parent][k]}
                self.assertEqual(len(changes), int(name != "control"))
            result = self.metrics(scores[name])
            if name == "C":
                result["gender_2"] = .70
            return result

        steps = list(run_series(run))
        self.assertEqual([step["next_base"] for step in steps], ["v2", "B", "B", "D", "D"])
        self.assertEqual(launched["B"]["species_cycles"], False)
        self.assertEqual(launched["D"]["gender_known_weight"], .35)
        self.assertTrue(launched["D"]["source_age_sampling"])
        self.assertEqual(launched["tau"]["joint_weight"], .2)
        self.assertEqual(steps[-1]["settings"]["logit_adj_tau"], .5)
        self.assertEqual(steps[0]["settings"], BASE)

    def test_composes_successes_and_detects_cumulative_loss(self):
        scores = iter([.25, .26, .259, .27, .28, .29, .30])
        final = list(run_series(lambda *args: self.metrics(next(scores))))[-1]
        self.assertEqual(final["settings"], dict(species_cycles=True, source_age_sampling=True,
                         gender_known_weight=.7, age_known_weight=.35, joint_weight=.2, logit_adj_tau=.25))
        a, b, c = self.metrics(.26), self.metrics(.27), self.metrics(.28)
        b["box_recall"] -= .002
        c["box_recall"] -= .003
        self.assertTrue(decide(c, {"b": b})["accepted"])
        self.assertEqual(decide(c, {"a": a, "b": b})["failed"], ["a/box_recall"])
        self.assertFalse(decide(self.metrics(float("nan")), {"a": a})["accepted"])

    def test_requires_completed_matching_report_and_recall_denominators(self):
        slices = {}
        for prefix, denoms in (("age", [200, 20000, 1300, 842]), ("gender", [14000, 4000, 4342])):
            slices.update({f"{prefix}_{i}": dict(targets=n, recall=.8) for i, n in enumerate(denoms)})
        slices.update(archive_video=dict(targets=6334, recall=.7), archive_photo=dict(targets=16008, recall=.8))
        raw = dict(images=20245, total_proposals=42116, species_431={"mAP50": .7},
                   exact_1283={"targets": 22342, "mAP50": .44, "mAP50-95": .28, "wAP50": .68})
        op = dict(params=dict(conf_s1=.2, person_direct_conf=.45, theta_bg=.7, theta_person=.5, protect_person=True),
                  empty_domain=dict(images=8269, joint_fp_animal_imgs=170),
                  human_domain=dict(all_images=7917, joint_animal_imgs=28, joint_person_img_recall=.95),
                  animal_domain_gating=dict(joint_box_recall_at_iou50=.92))
        report = dict(stage2_epoch=18, scoring=SCORE, reuse_props=True, operating_points=[op],
                      archive_animal_alpha100_ungated=raw,
                      archive_animal_alpha100_conf020_bg070_per050=dict(animal_boxes=dict(recall_at_iou50=slices)))
        self.assertEqual(summary(report)["exact95"], .28)
        with self.assertRaises(ValueError):
            summary(dict(report, stage2_epoch=16))
        slices["gender_1"]["targets"] -= 1
        with self.assertRaises(ValueError):
            summary(report)


@unittest.skipUnless(torch is not None, "requires torch and cv2")
class TestStage2Factors(unittest.TestCase):
    def test_train_only_weighting_and_both_sampler_modes(self):
        from pbiomon_stage2_sampling import source_age_weights
        from pbiomon_train_stage2 import SpeciesCycles, sample_balanced_epoch_indices
        from pbiomon_cascade_v2_joint_eval import attach_archive_origins

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows, items = [], []
            for i in range(76):
                origin = "archive_video" if i < 70 else "archive_photo"
                rows.append(dict(split="train", origin=origin, image=f"train/{i}.jpg",
                                 group_id="clip" if i < 68 else str(i)))
                items.append(dict(image=str(root / rows[-1]["image"]), sp_id=int(i >= 73), a_id=2 if i == 69 else 1))
            rows.append(dict(split="test", origin="archive_photo", image="test/s.jpg", group_id="held"))
            with gzip.open(root / "manifest.jsonl.gz", "wt") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            held = str(root / "test/s.jpg")
            weights = source_age_weights(items, root)
            with self.assertRaisesRegex(ValueError, "outside"):
                source_age_weights(items + [dict(items[1], image=held)], root)
            data = [{"image": held}]
            attach_archive_origins(root, data)
            self.assertEqual(data[0]["origin"], "archive_photo")
            with self.assertRaises(ValueError):
                attach_archive_origins(root, [{"image": items[0]["image"]}])
        self.assertGreater(weights[68], weights[0])
        self.assertGreater(weights[69], weights[0])
        self.assertGreaterEqual(weights.min(), .75 - 1e-10)
        self.assertLessEqual(weights.max(), 2. + 1e-10)
        for group in (weights[:73], weights[73:]):
            self.assertAlmostEqual(group.mean(), 1.)
        options = dict(samples_per_epoch=104, bg_ratio=.15, sqrt_power=.5, seed=2, epoch=1,
                       person_items=[{}] * 5, person_ratio=.1)
        raw = sample_balanced_epoch_indices(items, [{}] * 7, **options)
        sampled = sample_balanced_epoch_indices(items, [{}] * 7, replacement_weights=weights, **options)
        cycles = SpeciesCycles(items, 1, weights)
        cycled = cycles.apply(raw, 8)
        for changed in (sampled, cycled):
            self.assertNotEqual(changed, raw)
            for (pool, i), (pool2, j) in zip(raw, changed, strict=True):
                self.assertEqual(pool, pool2)
                if pool:
                    self.assertEqual(i, j)
                else:
                    self.assertEqual(items[i]["sp_id"], items[j]["sp_id"])
        self.assertEqual(cycles.unique_boxes, len({i for p, i in cycled if not p}))
        self.assertEqual(cycled, SpeciesCycles(items, 1, weights).apply(raw, 8))
        self.assertEqual(sampled, sample_balanced_epoch_indices(items, [{}] * 7, replacement_weights=weights, **options))

    def test_joint_nll_legal_only_unknown_supported_and_stable_at_extremes(self):
        from pbiomon_stage2_model import exact_label_nll
        from pbiomon_attr_head import _decode_age_probs, _decode_gender_probs

        valid = torch.zeros(2, 12, dtype=torch.bool)
        valid[0, [0, 5]] = True
        valid[1, 9] = True
        supervised = valid.clone()
        supervised[1, 9] = False
        sp = torch.tensor([[.5, -.5, 10., 30.], [-2., 2., 8., -1.]], requires_grad=True)
        g = torch.tensor([[.2, -.1, .4], [.3, 1., .2]], requires_grad=True)
        a = torch.tensor([[1., -.5, .1, .3], [.2, .1, .3, .4]], requires_grad=True)
        targets = [torch.tensor(x) for x in ([0, 1], [0, 2], [0, 1])]
        loss = exact_label_nll(sp, g, a, *targets, valid, supervised)
        pg = _decode_gender_probs(g)[0]
        pa = _decode_age_probs(a)[0]
        p = sp[0, :2].softmax(0)[0] * pg[0] * pa[0] / (pg[0] * pa[0] + pg[1] * pa[1])
        torch.testing.assert_close(loss, -p.log())
        loss.backward()
        for tensor in (sp, g, a):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertEqual(tensor.grad[1].abs().sum().item(), 0.)
        self.assertEqual(sp.grad[:, 2:].abs().sum().item(), 0.)
        extreme = exact_label_nll(sp, g * 10000., a * 10000., *targets, valid, supervised)
        self.assertTrue(torch.isfinite(extreme))

    def test_known_weights_independent_and_joint_skips_bg_person(self):
        from pbiomon_stage2_model import Stage2MultiTaskLoss, build_stage2_from_registry
        registry = [dict(id=i, name=str(i), species="t", gender=g, age=a)
                    for i, (g, a) in enumerate([("无法区分", "成体"), ("雌性", "亚成体")])]
        model = build_stage2_from_registry(registry, backbone_name="resnet18-tiny", pretrained=False,
                                           num_extra_classes=2, embed_dim=32, sp_emb_dim=8)
        logits = {key: torch.zeros(3, n, requires_grad=True)
                  for key, n in (("sp_logits", 3), ("gender_logits", 3), ("age_logits", 4))}
        targets = [torch.tensor(v) for v in ([0, 1, 2], [2, 0, 0], [2, 0, 0])]
        _, control = Stage2MultiTaskLoss(model)(logits, *targets)
        _, changed = Stage2MultiTaskLoss(model, gender_known_weight=.7)(logits, *targets)
        self.assertEqual(changed["loss_a"], control["loss_a"])
        self.assertGreater(changed["loss_g"], control["loss_g"])
        with self.assertRaises(ValueError):
            Stage2MultiTaskLoss(model, joint_weight=.2)
        crit = Stage2MultiTaskLoss(model, joint_weight=.2, annotated_classes=[True, True])
        loss, metrics = crit(logits, *targets)
        self.assertAlmostEqual(loss.item(), control["loss_total"] + .2 * metrics["loss_joint"], places=5)
        self.assertGreater(metrics["loss_joint"], 0.)
        bg_loss, bg = crit(logits, torch.tensor([1, 2, 2]), *targets[1:])
        self.assertEqual(bg["loss_joint"], 0.)
        bg_loss.backward()
        self.assertTrue(all(x.grad is not None for x in logits.values()))


if __name__ == "__main__":
    unittest.main()
