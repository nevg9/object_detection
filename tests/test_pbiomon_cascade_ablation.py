"""Stage-2 candidate controls, complementary scores and serial selection."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_stage2_ablation import BASE, LIMITS, SCORE, decide, progress, run_series, summary, training_args, with_probe

try:
    import cv2  # noqa: F401
    import numpy as np
    import torch
except ImportError:
    torch = None


class TestSelection(unittest.TestCase):
    @staticmethod
    def metrics(main=.28):
        return dict(exact50=main, **{name: .75 for name in LIMITS})

    def test_exact50_is_primary_and_the_target_is_independent_of_regression_screening(self):
        base = self.metrics(.46)
        self.assertFalse(decide(dict(base, exact95=.80), {"base": base})["accepted"])
        self.assertTrue(decide(dict(base, exact50=.47, exact95=.748), {"base": base})["accepted"])
        self.assertEqual([x["best"]["name"] for x in run_series(lambda *args: self.metrics(.6))], ["v2"])
        scores = iter([.45, .5999998, .6])
        steps = list(run_series(lambda *args: self.metrics(next(scores))))
        self.assertFalse(steps[0]["target_met"])
        self.assertTrue(steps[-1]["target_met"])
        self.assertEqual(steps[-1]["best"]["name"], "control")
        impaired = dict(self.metrics(.601), gender_0=.2)
        steps = list(run_series(lambda name, *args: base if name == "v2" else impaired))
        self.assertEqual(steps[-1]["next_base"], "v2")
        self.assertEqual(steps[-1]["best"]["name"], "A")

    def test_monitor_reads_only_complete_deployment_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.assertEqual(progress(p), {})
            (p / "train.log").write_text("[S2 Ep05/18] step 300/390 | tot=1.12\n")
            with (p / "metrics.jsonl").open("w") as f:
                for epoch, value in [(2, .43), (4, .42)]:
                    row = dict(epoch=epoch, deployment_scoring=SCORE, deployment={"exact_1283": {"mAP50": value}})
                    f.write(json.dumps(row) + "\n")
                f.write('{"epoch": 6')
            status = progress(p)
            self.assertEqual((status["epoch"], status["step"]), (5, 300))
            self.assertEqual(status["latest"], dict(epoch=4, exact50=.42))
            self.assertEqual(status["peak"], dict(epoch=2, exact50=.43))

    def test_probe_does_not_modify_full_training_settings(self):
        step = next(run_series(lambda *args: self.metrics(.42)))
        selected = with_probe(step, {"0.25": {"scores": self.metrics(.61)}})
        self.assertTrue(selected["target_met"])
        self.assertFalse(step["target_met"])
        self.assertEqual(selected["best"]["name"], "probe-0.25")
        self.assertEqual(selected["next_base"], "v2")
        self.assertEqual(selected["settings"], BASE)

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
        raw = dict(images=20245, total_proposals=42116, routed_to_stage2=42116, species_431={"mAP50": .7},
                   exact_per_class=[dict(id=i, targets=1 if i else 22342-394, ap50=.4399998) for i in range(395)],
                   exact_1283={"targets": 22342, "classes": 395, "mAP50": .44, "mAP50-95": .28, "wAP50": .68})
        op = dict(params=dict(conf_s1=.2, person_direct_conf=.45, theta_bg=.7, theta_person=.5, protect_person=True),
                  empty_domain=dict(images=8269, joint_fp_animal_imgs=170),
                  human_domain=dict(all_images=7917, joint_animal_imgs=28, joint_person_img_recall=.95),
                  animal_domain_gating=dict(joint_box_recall_at_iou50=.92))
        report = dict(stage2_epoch=18, scoring=SCORE, reuse_props=True, operating_points=[op],
                      archive_animal_alpha100_ungated=raw,
                      archive_animal_alpha100_conf020_bg070_per050=dict(animal_boxes=dict(recall_at_iou50=slices)))
        self.assertEqual(summary(report)["exact95"], .28)
        self.assertAlmostEqual(summary(report)["exact50"], .4399998, places=9)
        raw["exact_per_class"][1]["id"] = 0
        with self.assertRaisesRegex(ValueError, "breakdown"):
            summary(report)
        raw["exact_per_class"][1]["id"] = 1
        with self.assertRaises(ValueError):
            summary(dict(report, stage2_epoch=16))
        slices["gender_1"]["targets"] -= 1
        with self.assertRaises(ValueError):
            summary(report)


@unittest.skipUnless(torch is not None, "requires torch and cv2")
class TestStage2Factors(unittest.TestCase):
    def test_neighbor_prior_pools_only_the_same_species_and_age(self):
        from pbiomon_stage2_probe import neighbor_prior
        s = dict(cls_to_sp=[0, 0, 0, 1], cls_to_a=[1, 1, 2, 1])
        boxes = {"0": 60, "1": 30, "2": 5, "3": 1000}
        age = neighbor_prior(s, boxes, "age")
        exact = neighbor_prior(s, boxes, "exact")
        np.testing.assert_allclose(age, np.log([95, 95, 10, 1005]))
        np.testing.assert_allclose(exact, np.log([65, 35, 10, 1005]))
        np.testing.assert_allclose(neighbor_prior(s, boxes, "mixed"), (age + exact)/2, rtol=1e-6)

    def test_neighbors_compare_classes_in_one_species_only(self):
        from pbiomon_stage2_probe import neighbor_evidence

        labels = np.repeat([0, 1, 2, 3], [30, 30, 100, 1])
        species = np.array([0, 0, 1, 2])
        bank = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 0.]])[labels]
        queries = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
        p = np.array([[.7, .2, .1], [.7, .2, .1], [.09, .81, .1]])
        output = list(neighbor_evidence(bank, labels, queries, species, p))
        self.assertEqual([c for _, c, _ in output], [0, 1])
        for idx, c, vote in output:
            np.testing.assert_array_equal(idx, [0, 1])
            self.assertAlmostEqual(vote[c], np.log(.35 + .65 / .5), places=5)
            self.assertEqual(vote[1-c], -1.)

    def test_prior_correction_uses_training_frequencies_and_applies_species_prior_once(self):
        from pbiomon_stage2_probe import adjust_head_prior

        key = (0, 0)
        raw = np.array([.25, .75])
        original = {key: (.15, .05, raw, np.array([.5, .25, .25]), np.array([.25]*4))}
        logits = {key: np.zeros(3, dtype=np.float32)}
        args = (logits, original, np.array([4, 1, 4]), 4, np.array([16, 1, 4]),
                np.array([0, 0, 1]), np.array([3., 1.]))
        adjusted, pred = adjust_head_prior(*args, power=1., species_weight=.5)
        np.testing.assert_allclose(np.exp(adjusted[key]), [4., .5, 1.], rtol=1e-6)
        pooled = pred[key][2] * args[-1]
        self.assertAlmostEqual(pooled[0] / pooled[1], 4.5 ** .5, places=5)
        self.assertEqual(pred[key][:2], original[key][:2])
        self.assertIs(pred[key][3], original[key][3])
        self.assertIs(pred[key][4], original[key][4])
        np.testing.assert_array_equal(original[key][2], [.25, .75])
        np.testing.assert_array_equal(logits[key], np.zeros(3))
        options = dict(power=.5, species_weight=.2, support=32., cls_ga=(np.array([0, 1, 2]), np.array([0, 1, 2])))
        shrunk, pooled = adjust_head_prior(*args, **options)
        self.assertTrue(np.isfinite(pooled[key][2]).all())
        shifted, _ = adjust_head_prior({key: np.array([42., 42., -32.])}, *args[1:], **options)
        np.testing.assert_allclose(shrunk[key], shifted[key], rtol=1e-5)
        # The original second class has conditional mass 1/3. The frequency-adjusted
        # head assigns it sqrt(.5) / (sqrt(4) + sqrt(.5)) and has one training example.
        q = np.sqrt(.5) / (2 + np.sqrt(.5))
        self.assertAlmostEqual(shrunk[key][1], np.log(.25 * .25) + np.log(3 * q) / np.sqrt(33), places=6)
        with self.assertRaises(ValueError):
            adjust_head_prior(*args, power=-1, species_weight=.5)

    def test_conditional_age_uses_only_multi_age_species_and_preserves_gender_odds(self):
        from pbiomon_stage2_probe import fit_age

        schema = dict(nc_sp=2, cls_to_sp=[0, 0, 0, 1], cls_to_a=[1, 1, 2, 1])
        x = torch.tensor([[1., .5], [.8, .3], [-1., .1], [100., 20.]])
        w, b, losses, used = fit_age(x, torch.arange(4), schema, 2)
        self.assertEqual(used, 3)
        self.assertTrue(np.isfinite(losses).all())
        torch.testing.assert_close(w[0], w[1])
        torch.testing.assert_close(b[0], b[1])
        self.assertGreater((w[0] - w[2]).abs().sum(), 0.)
        with self.assertRaisesRegex(ValueError, "multiple age"):
            fit_age(x[:2], torch.tensor([0, 1]), schema, 1)

    def test_conditional_head_leaves_species_distribution_intact(self):
        from pbiomon_cascade_eval import compose_exact_scores

        sp = np.array([.75, .25])
        g, a = np.array([.5, .3, .2]), np.array([.4, .2, .2, .2])
        sids, joint = np.array([0, 0, 1]), np.array([0, 5, 9])
        valid = np.zeros((2, 12))
        valid[sids, joint] = 1.
        scores = compose_exact_scores(sp, g, a, valid, sids, joint,
                                      head_logits=np.array([-1000., 1000., -999.]), head_weight=.5)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(np.bincount(sids, weights=scores), sp)
        self.assertEqual(scores.argmax(), 1)

    def test_probe_samples_captures_without_held_out_or_null_labels(self):
        from pbiomon_stage2_probe import select_boxes

        registry = [dict(id=0, name="x", species="x", gender="无法区分", age="成体"),
                    dict(id=1, name="y", species="y", gender=None, age=None)]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            index = folder / "index.gz"
            manifest = folder / "manifest.jsonl.gz"
            frames = [dict(image=str(i), split="train", group_id="clip" if i < 10 else str(i)) for i in range(12)]
            held = dict(image="held", split="test", group_id="held")
            (folder / "train.txt").write_text("".join(f"{r['image']}\n" for r in frames))

            def write_rows(file, rows):
                with gzip.open(file, "wt") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")

            write_rows(manifest, frames + [held])
            items = [dict(image=str(folder / str(i)), is_bg=False, norm_xywh=[.5]*4, sp_id=int(i == 11),
                          g_id=0, a_id=int(i != 11)) for i in range(12)]
            write_rows(index, items)
            rows, missing = select_boxes(folder, index, registry, 2, 0)
            self.assertEqual((len(rows), missing), (2, 1))
            self.assertIn(items[10]["image"], {r["image"] for r in rows})
            self.assertEqual(select_boxes(folder, index, registry, 2, 0)[0], rows)
            write_rows(index, items + [dict(items[0], image=str(folder / "held"))])
            with self.assertRaisesRegex(ValueError, "training animal"):
                select_boxes(folder, index, registry, 2, 0)
            write_rows(manifest, frames + [dict(held, group_id="clip")])
            with self.assertRaisesRegex(ValueError, "capture split"):
                select_boxes(folder, index, registry, 2, 0)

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
