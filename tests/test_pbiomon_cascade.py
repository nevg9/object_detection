#!/usr/bin/env python3
"""Unit tests for Pbiomon two-stage cascade crop utilities, Stage-2 model, loss, and evaluation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    import cv2  # noqa: F401
    import torch

    HAS_TORCH_CV2 = True
except Exception:
    HAS_TORCH_CV2 = False


def _mini_registry():
    return [
        {"id": 0, "name": "spA_u_u", "species": "spA", "gender": "无法区分", "age": "无法区分"},
        {"id": 1, "name": "spA_m_a", "species": "spA", "gender": "雄性", "age": "成体"},
        {"id": 2, "name": "spA_f_a", "species": "spA", "gender": "雌性", "age": "成体"},
        {"id": 3, "name": "spA_u_j", "species": "spA", "gender": "无法区分", "age": "幼体"},
        {"id": 4, "name": "spB_u_u", "species": "spB", "gender": "无法区分", "age": "无法区分"},
        {"id": 5, "name": "spB_m_s", "species": "spB", "gender": "雄性", "age": "亚成体"},
    ]


@unittest.skipUnless(HAS_TORCH_CV2, "requires torch and cv2")
class TestPbiomonCascade(unittest.TestCase):
    def test_cycles_keep_species_and_negative_slots_and_skip_incomplete_ddp_batches(self):
        from pbiomon_train_stage2 import SpeciesCycles, sample_balanced_epoch_indices

        items = [{"sp_id": sp} for sp in [7] * 17 + [5] * 9 + [9]]
        ranks = [SpeciesCycles(items, seed=10) for _ in range(2)]
        draws = {7: [], 5: [], 9: []}
        for epoch in range(1, 12):
            baseline = sample_balanced_epoch_indices(
                items, [{}] * 7, samples_per_epoch=23, bg_ratio=0.2, sqrt_power=0.5,
                person_items=[{}] * 5, person_ratio=0.1, seed=10, epoch=epoch,
            )
            schedules = [rank.apply(baseline, global_batch_size=8) for rank in ranks]
            self.assertEqual(schedules[0], schedules[1])
            self.assertEqual(len(schedules[0]), 16)
            for (pool, idx), (new_pool, pick) in zip(baseline, schedules[0]):
                self.assertEqual(pool, new_pool)
                if pool:
                    self.assertEqual(idx, pick)
                else:
                    sp = items[idx]["sp_id"]
                    self.assertEqual(items[pick]["sp_id"], sp)
                    draws[sp].append(pick)
            self.assertEqual(ranks[0].unique_boxes, sum(len(set(v)) for v in draws.values()))
        for sp, indices in draws.items():
            pool = {i for i, it in enumerate(items) if it["sp_id"] == sp}
            self.assertGreater(len(indices), len(pool))
            for start in range(0, len(indices), len(pool)):
                chunk = indices[start:start + len(pool)]
                self.assertEqual(len(chunk), len(set(chunk)))
                if len(chunk) == len(pool):
                    self.assertEqual(set(chunk), pool)
        with self.assertRaises(ValueError):
            ranks[0].apply([(0, 1)], global_batch_size=2)

    def test_animal_box_diagnostics_count_unknowns_and_match_each_target_once(self):
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_cascade_eval import _diagnose_animal_boxes

        schema = build_attribute_schema(_mini_registry())
        prop = dict(xyxy=[0, 0, 20, 20], conf=0.9)
        gt = dict(xyxy=prop["xyxy"], sp_id=0, g_id=0, a_id=3)
        row = dict(proposals=[{**prop, "conf": 0.1}, prop], gts=[gt], origin="archive_video")
        records = [row, {**row, "proposals": []}, {**row, "gts": [{**gt, "g_id": 1}]}]
        # The low-confidence duplicate must not repair the higher-ranked prediction.
        result = _diagnose_animal_boxes(records, [[(0.1, 3), (0.9, 1)], [], [(0.1, 1), (0.9, 3)]], schema)
        self.assertEqual(result["detector_ap50"], result["fused_objectness_ap50"])
        det = result["detector_joint_metrics"]
        self.assertEqual((det["kept"], det["matched50"], det["targets"]), (2, 2, 3))
        self.assertEqual(det["recall50"], 2/3)
        self.assertEqual(det["precision50"], 1.)
        self.assertEqual(result["top1_at_iou50"], dict(
            targets=3, matched=2, wrong_species=0, gender_only=1, age_only=0, both_attributes=1,
            exact=0, unknown_to_known_gender=1, known_to_unknown_gender=1,
        ))
        recall = result["recall_at_iou50"]
        self.assertEqual(recall["gender_0"], dict(targets=2, correct=0, recall=0.))
        self.assertEqual(recall["age_3"], dict(targets=3, correct=1, recall=1/3))
        self.assertEqual(recall["archive_video"], dict(targets=3, correct=0, recall=0.))

    def test_detector_metrics_separate_iou_levels_and_count_false_positives(self):
        from pbiomon_cascade_eval import detector_metrics
        box = dict(xyxy=[0, 0, 10, 6], conf=0.20)
        records = [dict(proposals=[box], gts=[dict(xyxy=[0, 0, 10, 10])]),
                   dict(proposals=[box], gts=[])]
        result = detector_metrics(records)
        self.assertGreater(result["ap50"], 0)
        self.assertEqual(result["ap75"], 0)
        self.assertEqual(result["precision50"], .5)
        self.assertEqual(result["recall50"], 1.)
        self.assertEqual(detector_metrics(records, threshold=.21)["kept"], 0)
        self.assertEqual(detector_metrics([dict(proposals=[], gts=[box])])["recall50"], 0)
        self.assertEqual(detector_metrics([records[1]])["ap50"], 0)

    def test_training_prior_and_conditional_attribute_scores(self):
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_cascade_eval import combine_stage1_stage2_box, compose_exact_scores, species_prior_weights

        schema = build_attribute_schema(_mini_registry())
        counts = {"0": 6, "1": 3, "4": 1}
        weights = species_prior_weights(schema, counts, 0.5)
        np.testing.assert_allclose(weights, [3, 1])
        self.assertIsNone(species_prior_weights(schema, counts, 0))
        with self.assertRaises(ValueError):
            species_prior_weights(schema, counts, float("nan"))
        raw = np.array([0.5, 0.5])
        obj, species = combine_stage1_stage2_box(0.8, -1, 0.2, raw, species_weights=weights)
        np.testing.assert_allclose(raw, [0.5, 0.5])
        np.testing.assert_allclose(species, [0.75, 0.25])
        self.assertAlmostEqual(obj, 0.8)

        sp = np.asarray(schema["cls_to_sp"])
        ga = np.asarray(schema["cls_to_g"]) * 4 + schema["cls_to_a"]
        valid = np.zeros((2, 12))
        valid[sp, ga] = 1
        args = (species, np.full(3, 1/3), np.full(4, 0.25), valid, sp, ga)
        np.testing.assert_allclose(compose_exact_scores(*args), [0.75/4] * 4 + [0.25/2] * 2)
        # Temper only the probability conditional on species, never the species score.
        np.testing.assert_allclose(compose_exact_scores(*args, power=0.5), [0.375] * 4 + [0.25/np.sqrt(2)] * 2)

    def test_joint_routing_keeps_people_and_counts_animal_alerts(self):
        from pbiomon_cascade_v2_joint_eval import evaluate_joint_operating_point

        box = {"xyxy": [0, 0, 20, 20], "cls": 0, "conf": 0.3}
        person = {**box, "cls": 1}
        opts = dict(conf_s1=0.2, person_direct_conf=0.45, theta_bg=0.7, theta_person=0.5)
        args = (
            [{"preds": [box]}], {(0, 0): (0.7, 0.)},
            [{"image": "human", "gts": [person], "preds": [person, box], "is_ir": True}],
            {(0, 0): (0.9, 0.), (0, 1): (0., 0.)}, {"human"},
            [{"gts": [box], "proposals": [box]}], {(0, 0): (0.6, 0.)},
        )
        old = evaluate_joint_operating_point(*args, **opts)
        self.assertEqual(old["human_domain"]["stage2_lost_person_imgs"], 1)
        result = evaluate_joint_operating_point(*args, **opts, protect_person=True)
        self.assertEqual(result["empty_domain"]["joint_empty_acc"], 1)
        self.assertEqual(result["human_domain"]["ir_joint_recall"], 1)
        self.assertEqual(result["human_domain"]["joint_animal_imgs"], 1)
        self.assertEqual(result["animal_domain_gating"]["joint_box_recall_at_iou50"], 1)

    def test_crop_extraction_metadata_and_ir_detection(self):
        from pbiomon_crop_utils import box_iou_matrix, extract_square_crop, is_night_ir_bgr

        gray_img = np.full((300, 400, 3), 120, dtype=np.uint8)
        color_img = np.zeros((300, 400, 3), dtype=np.uint8)
        color_img[:, :, 2] = 200
        self.assertEqual(is_night_ir_bgr(gray_img), 1.0)
        self.assertEqual(is_night_ir_bgr(color_img), 0.0)

        rng = np.random.default_rng(7)
        rgb, meta = extract_square_crop(
            color_img, (10.0, 20.0, 110.0, 80.0), context_margin=0.12, jitter=0.1, rng=rng, out_size=128
        )
        self.assertEqual(rgb.shape, (128, 128, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(meta.shape, (5,))
        self.assertEqual(meta[4], 0.0)
        self.assertGreater(meta[0], 0.0)
        self.assertLessEqual(meta[0], 1.0)

        ious = box_iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [20, 20, 30, 30]]))
        self.assertAlmostEqual(float(ious[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(ious[0, 1]), 0.0, places=5)

    def test_stage2_model_forward_loss_ddp_grads_and_compose(self):
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_stage2_model import Stage2CascadeClassifier, Stage2MultiTaskLoss

        schema = build_attribute_schema(_mini_registry())
        model = Stage2CascadeClassifier(
            schema,
            backbone_name="resnet18-tiny",
            pretrained=False,
            embed_dim=64,
            sp_emb_dim=16,
            dropout=0.1,
        )
        model.set_priors({"0": 100, "1": 10}, [1.0, 1.8, 2.2])
        crit = Stage2MultiTaskLoss(model, logit_adj_tau=0.5, label_smoothing=0.05)

        x = torch.randn(4, 3, 96, 96)
        meta = torch.rand(4, 5)
        t_sp = torch.tensor([0, 0, 1, 2], dtype=torch.long)  # idx 2 is BG reject class
        t_g = torch.tensor([1, 2, 1, 0], dtype=torch.long)
        t_a = torch.tensor([1, 3, 2, 0], dtype=torch.long)

        model.train()
        out = model(x, meta)
        self.assertEqual(out["sp_logits"].shape, (4, 3))
        self.assertEqual(out["age_logits"].shape, (4, 4))
        self.assertEqual(out["gender_logits"].shape, (4, 3))

        loss, m_dict = crit(out, t_sp, t_g, t_a)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m_dict["loss_total"], 0.0)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing, [], f"Missing grads: {missing}")

        # All-BG batch must still touch all parameters cleanly for DDP find_unused_parameters=False
        model.zero_grad()
        loss_bg, _ = crit(model(x, meta), torch.full((4,), 2, dtype=torch.long), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
        self.assertTrue(torch.isfinite(loss_bg))
        loss_bg.backward()
        missing_bg = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing_bg, [], f"All-BG missing grads: {missing_bg}")

        model.eval()
        probs = model.predict_probs(x, meta)
        p_ex = model.compose_exact_1283(probs["p_species"], probs["p_gender"], probs["p_age"])
        self.assertEqual(p_ex.shape, (4, 6))
        self.assertTrue(torch.allclose(p_ex.sum(dim=-1), torch.ones(4), atol=1e-4))

    def test_cascade_fusion_gating_and_eval_sanity(self):
        from pbiomon_attr_head import build_attribute_schema
        from pbiomon_cascade_eval import (
            combine_stage1_stage2_box,
            evaluate_cascade_records,
            should_route_to_stage2,
        )

        s_obj, p_sp = combine_stage1_stage2_box(
            0.8, 0, 0.1, np.array([0.2, 0.8], dtype=np.float32), alpha=0.5, beta=0.3
        )
        self.assertGreater(s_obj, 0.0)
        self.assertAlmostEqual(float(p_sp.sum()), 1.0, places=5)
        self.assertFalse(should_route_to_stage2(0.9, 0.9, gate_conf=0.85))
        self.assertTrue(should_route_to_stage2(0.7, 0.7, gate_conf=0.85))

        schema = build_attribute_schema(_mini_registry())
        records = [
            {
                "image": "dummy1.jpg",
                "w": 100,
                "h": 100,
                "proposals": [{"xyxy": [10, 10, 50, 50], "conf": 0.9, "exact_cls": 1, "sp_id": 0, "g_id": 1, "a_id": 1}],
                "gts": [{"xyxy": [10, 10, 50, 50], "exact_cls": 1, "sp_id": 0, "g_id": 1, "a_id": 1}],
            },
            {
                "image": "dummy2.jpg",
                "w": 100,
                "h": 100,
                "proposals": [{"xyxy": [20, 20, 80, 80], "conf": 0.6, "exact_cls": 0, "sp_id": 0, "g_id": 0, "a_id": 0}],
                "gts": [{"xyxy": [20, 20, 80, 80], "exact_cls": 5, "sp_id": 1, "g_id": 1, "a_id": 2}],
            },
        ]
        train_counts = {"0": 100, "1": 100, "2": 50, "3": 15, "4": 5, "5": 20}
        res_s1 = evaluate_cascade_records(records, None, schema=schema, train_class_counts=train_counts)
        self.assertAlmostEqual(res_s1["exact_1283"]["mAP50"], 0.4975, places=2)

        # Stage-2 fixes the second box's species & attributes -> mAP50 jumps to ~1.0
        s2_preds = {
            (0, 0): (0.01, np.array([0.99, 0.01], dtype=np.float32), np.array([0.01, 0.98, 0.01], dtype=np.float32), np.array([0.01, 0.97, 0.01, 0.01], dtype=np.float32)),
            (1, 0): (0.02, np.array([0.02, 0.98], dtype=np.float32), np.array([0.01, 0.98, 0.01], dtype=np.float32), np.array([0.01, 0.01, 0.97, 0.01], dtype=np.float32)),
        }
        res_s2 = evaluate_cascade_records(records, s2_preds, schema=schema, train_class_counts=train_counts,
                                          alpha=0.5, beta=0.0, box_diagnostics=True, class_diagnostics=True)
        self.assertEqual([r["id"] for r in res_s2["exact_per_class"]], [1, 5])
        for r in res_s2["exact_per_class"]:
            self.assertEqual([r[k] for k in ("targets", "covered", "species_emitted", "exact_emitted", "matched50")],
                             [1] * 5)
            self.assertGreaterEqual(r["ap50"], .99)
        self.assertAlmostEqual(np.mean([r["ap50"] for r in res_s2["exact_per_class"]]),
                               res_s2["exact_1283"]["mAP50"], places=6)
        missed = evaluate_cascade_records(records, {(0, 0): s2_preds[0, 0], (1, 0): s2_preds[0, 0]},
                                          schema=schema, train_class_counts=train_counts, top_k_exact=1,
                                          class_diagnostics=True)
        self.assertEqual(missed["exact_per_class"][1],
                         dict(id=5, train_images=20, targets=1, covered=1, species_emitted=0,
                              exact_emitted=0, predictions=0, matched50=0, ap50=0.))
        self.assertEqual(res_s2["animal_boxes"]["top1_at_iou50"]["exact"], 2)
        self.assertGreaterEqual(res_s2["animal_boxes"]["detector_ap50"], 0.99)
        self.assertGreater(res_s2["exact_1283"]["mAP50"], res_s1["exact_1283"]["mAP50"])
        self.assertGreaterEqual(res_s2["species_431"]["mAP50"], 0.99)
        self.assertAlmostEqual(res_s2["attributes_at_025"]["gender_acc"], 1.0, places=4)
        self.assertAlmostEqual(res_s2["attributes_at_025"]["age_acc"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
