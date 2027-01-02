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
    def test_patch_statistics_exclude_registers_and_leave_all_base_outputs_unchanged(self):
        from types import SimpleNamespace
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_stage2_model import build_stage2_from_registry
        from pbiomon_stage2_online import OnlineExactHead, compile_stage2

        class Tokens(torch.nn.Module):
            def forward(self, pixel_values):
                z = pixel_values[:, 0, :16, :16].flatten(1)
                return SimpleNamespace(last_hidden_state=torch.stack((z, z + 100, z - 100, z + 1, z + 5), 1))

        registry = [dict(id=i, name=str(i), species="x", gender="无法区分", age=a)
                    for i, a in enumerate(("亚成体", "成体"))]
        model = build_stage2_from_registry(registry, backbone_name="resnet18-tiny", pretrained=False,
                                           num_extra_classes=2, embed_dim=32, sp_emb_dim=8).eval()
        x, meta = torch.rand(3, 3, 32, 32), torch.rand(3, 5)
        with self.assertRaisesRegex(ValueError, "DINOv2"):
            model.backbone(x, patch_std=True)
        model.backbone.kind, model.backbone.num_registers, model.backbone.net = "dinov2", 2, Tokens()
        old = model.predict_probs(x, meta, return_features=True)
        new = model.predict_probs(x, meta, return_features=True, patch_std=True)
        for k in old.keys() - {"features"}:
            torch.testing.assert_close(old[k], new[k], atol=0, rtol=0)
        torch.testing.assert_close(old["features"], new["features"][:, :512])
        torch.testing.assert_close(new["features"][:, 512:], torch.full((3, 256), 2.))
        state = dict(counts=torch.tensor([2, 2]), center=torch.zeros(768), scale=torch.ones(768),
                     weight=torch.randn(2, 768) * .01, bias=torch.zeros(2),
                     metadata=dict(checkpoint_sha256="test", sample=dict(registry_sha256="test", cap=2,
                                                                         patch_std=True)))
        head = OnlineExactHead(state, build_attribute_schema(registry), torch.tensor([2, 2]), torch.ones(1))
        combined = compile_stage2(model, torch.jit.script(head), 32, .12)
        self.assertEqual(combined(x, meta, torch.ones(3))["exact_scores"].shape, (3, 2))

    def test_mismatched_feature_shards_are_rejected(self):
        from pbiomon_stage2_probe import load_training
        from pbiomon_train import checksum
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "classes.json").write_text("[]")
            (root / "train.txt").write_text("a\nb\n")
            with gzip.open(root / "sample.jsonl.gz", "wt") as stream:
                stream.write('{"label":0}\n{"label":1}\n')
            info = dict(split="train", train_sha256=checksum(root / "train.txt"),
                        registry_sha256=checksum(root / "classes.json"),
                        plan_sha256=checksum(root / "sample.jsonl.gz"))
            (root / "sample.json").write_text(json.dumps(info))
            def make(rank, patch):
                np.savez(root / f"train-{rank}.npz", features=np.ones((1, 6)), valid=np.array([True]),
                         world=2, rank=rank, plan_sha256=info["plan_sha256"], checkpoint_sha256="check",
                         patch_std=patch)
            make(0, True)
            make(1, False)
            with self.assertRaisesRegex(ValueError, "Incompatible training features"):
                load_training(root, root, "check")
            make(1, True)
            meta, x, labels = load_training(root, root, "check")
            self.assertTrue(meta["patch_std"])
            self.assertEqual(x.shape, (2, 6))
            self.assertEqual(labels.tolist(), [0, 1])

    def test_pairwise_loss_uses_only_same_species_different_labels(self):
        from pbiomon_stage2_probe import WithinSpeciesPairs, fit_global
        y = torch.tensor([4, 1, 1, 2, 1, 3, 2, 4, 4])
        species = torch.tensor([0, 0, 0, 0, 1, 1])
        counts = torch.bincount(y, minlength=len(species))
        draw = WithinSpeciesPairs(y, counts, species)
        for _ in range(10):
            negative = draw.draw()
            use = negative >= 0
            self.assertTrue(torch.equal(use, y != 4))
            self.assertTrue(torch.equal(species[y[negative[use]]], species[y[use]]))
            self.assertTrue((y[negative[use]] != y[use]).all())
        solo = WithinSpeciesPairs(y, counts, torch.arange(len(counts)))
        self.assertTrue((solo.draw() == -1).all())
        x = torch.randn(len(y), 8)
        for strength in (0., .5):
            torch.manual_seed(42)
            w, b, loss = fit_global(x, y, counts, 3, 2, species=species, ranking_weight=strength)
            self.assertEqual(w.shape, (len(counts), x.shape[1]))
            self.assertTrue(np.isfinite(loss).all())
            if strength == 0.:
                ref = w.detach().clone()
            else:
                self.assertFalse(torch.equal(w, ref))
        with self.assertRaises(ValueError):
            fit_global(x, y, counts, 3, 2, ranking_weight=-.5)

    def test_legacy_replay_only_ignores_new_detector_diagnostics(self):
        from pbiomon_stage2_probe_eval import verify_baseline
        key = "archive_animal_alpha100_ungated"
        original = {key: {"animal_boxes": {"detector_ap50": .95}}}
        updated = {key: {"animal_boxes": {"detector_ap50": .95, "detector_joint_metrics": {"ap50": .94}}}}
        verify_baseline(updated, original)
        updated[key]["animal_boxes"]["detector_ap50"] = .8
        with self.assertRaises(ValueError):
            verify_baseline(updated, original)

    def test_online_exact_head_reload_single_pass_and_offline_parity(self):
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_cascade_eval import combine_stage1_stage2_box, compose_exact_scores
        from pbiomon_stage2_model import build_stage2_from_registry
        from pbiomon_stage2_online import OnlineExactHead, compile_stage2, load_online_head, predict_online
        from pbiomon_stage2_probe import adjust_head_prior, normalized_features

        torch.manual_seed(7)
        registry = [dict(id=i, name=str(i), species=s, gender=g, age=a) for i, (s, g, a) in enumerate([
            ("a", "雄性", "成体"), ("a", "雌性", "亚成体"), ("b", "无法区分", "幼体")])]
        schema = build_attribute_schema(registry)
        model = build_stage2_from_registry(registry, backbone_name="resnet18-tiny", pretrained=False,
                                           num_extra_classes=2, embed_dim=32, sp_emb_dim=8).eval()
        d = model.backbone.feat_dim
        state = dict(counts=torch.tensor([5, 3, 0]), center=torch.randn(d), scale=torch.rand(d) + .5,
                     weight=torch.randn(3, d) * .02, bias=torch.randn(3),
                     metadata=dict(checkpoint_sha256="test", sample=dict(registry_sha256="test", cap=5)))
        boxes = torch.tensor([10, 7, 0])
        prior = torch.tensor([2., 4.])
        module = OnlineExactHead(state, schema, boxes, prior)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "head.ts")
            torch.jit.save(torch.jit.script(module), path)
            head = load_online_head(path, "test", "test")
            with self.assertRaisesRegex(ValueError, "different model"):
                load_online_head(path, "other", "test")
        images, meta, scores = torch.randn(3, 3, 64, 64), torch.zeros(3, 5), torch.tensor([.8, .23, .95])
        calls = []
        handle = model.backbone.register_forward_hook(lambda m, inp, v: calls.append(v))
        result = predict_online(model, head, images, meta, scores)
        handle.remove()
        self.assertEqual(len(calls), 1)
        base = model.predict_probs(images, meta)
        self.assertNotIn("features", base)
        for k in ("p_person", "p_bg", "p_gender", "p_age"):
            torch.testing.assert_close(result[k], base[k])
        x = normalized_features(calls[0], state["center"], state["scale"])
        raw = torch.nn.functional.linear(x, state["weight"], state["bias"]).numpy()
        raw[:, 2] = 0.
        P = {i: tuple(base[k][i].numpy() for k in ("p_bg", "p_person", "p_species", "p_gender", "p_age"))
             for i in range(3)}
        sp, g, a = (np.array(schema["cls_to_" + k]) for k in ("sp", "g", "a"))
        logits, pooled = adjust_head_prior(dict(enumerate(raw)), P, state["counts"].numpy(), 5, boxes.numpy(),
                                          sp, prior.numpy(), .5, .2, support=32., cls_ga=(g, a))
        for i in P:
            bg, _, prob, pg, pa = pooled[i]
            det, s = combine_stage1_stage2_box(scores[i], -1, bg, prob, alpha=1., species_weights=prior.numpy())
            exact = compose_exact_scores(s, pg, pa, None, sp, g * 4 + a, power=.65, head_logits=logits[i],
                                         head_weight=.25)
            np.testing.assert_allclose(result["p_species"][i], s, atol=2e-6)
            np.testing.assert_allclose(result["exact_scores"][i], det * exact, atol=2e-6)
            single = predict_online(model, head, images[i:i+1], meta[i:i+1], scores[i:i+1])
            torch.testing.assert_close(single["exact_scores"][0], result["exact_scores"][i])
        bundled = compile_stage2(model, head, 64, .12)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "stage2.pt")
            torch.jit.save(bundled, path)
            reloaded = torch.jit.load(path)
        self.assertEqual(reloaded.registry_sha256, "test")
        self.assertEqual(reloaded.image_size, 64)
        self.assertEqual(reloaded.context_margin, .12)
        outputs = reloaded(images, meta, scores)
        for key in result:
            torch.testing.assert_close(outputs[key], result[key])
        with self.assertRaises(torch.jit.Error):
            reloaded(images, meta, scores[:1])
        with self.assertRaises(torch.jit.Error):
            reloaded(images[:, :, :-1], meta, scores)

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
