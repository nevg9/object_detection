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
        res_s2 = evaluate_cascade_records(records, s2_preds, schema=schema, train_class_counts=train_counts, alpha=0.5, beta=0.0)
        self.assertGreater(res_s2["exact_1283"]["mAP50"], res_s1["exact_1283"]["mAP50"])
        self.assertGreaterEqual(res_s2["species_431"]["mAP50"], 0.99)
        self.assertAlmostEqual(res_s2["attributes_at_025"]["gender_acc"], 1.0, places=4)
        self.assertAlmostEqual(res_s2["attributes_at_025"]["age_acc"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
