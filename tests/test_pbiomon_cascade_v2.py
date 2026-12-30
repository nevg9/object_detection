#!/usr/bin/env python3
"""Unit tests for Cascade v2 human auto-labeling and Stage-1 dataset builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pbiomon_crop_utils import write_jsonl_gz
from pbiomon_human_autolabel import (
    BUCKET_A,
    BUCKET_B,
    BUCKET_C,
    BUCKET_D,
    classify_human_image_boxes,
    merge_autolabel_rescue,
    summarize_records,
    write_yolo_labels,
    xyxy_to_yolo_line,
)
from pbiomon_cascade_v2_dataset import build_stage1_dataset


class TestHumanAutolabel(unittest.TestCase):
    def test_bucket_a_pure_person_ignores_overlapping_animal_fp(self):
        # B-v4 fires on the human with high IoU -> should be ignored -> Bucket A
        res = classify_human_image_boxes(
            person_dets=[{"xyxy": [100, 100, 300, 500], "conf": 0.82}],
            animal_dets=[{"xyxy": [110, 110, 295, 490], "conf": 0.71, "cls": 10}],
            img_w=1000,
            img_h=1000,
        )
        self.assertEqual(res["bucket"], BUCKET_A)
        self.assertEqual(len(res["person_boxes"]), 1)
        self.assertEqual(len(res["animal_boxes"]), 0)

    def test_bucket_b_clean_cooccurrence(self):
        # Distinct person + high-confidence animal -> Bucket B dual-class
        res = classify_human_image_boxes(
            person_dets=[{"xyxy": [50, 100, 250, 600], "conf": 0.78}],
            animal_dets=[{"xyxy": [600, 400, 900, 800], "conf": 0.72, "cls": 5}],
            img_w=1000,
            img_h=1000,
        )
        self.assertEqual(res["bucket"], BUCKET_B)
        self.assertEqual(len(res["person_boxes"]), 1)
        self.assertEqual(len(res["animal_boxes"]), 1)

    def test_bucket_c_lowconf_or_miss(self):
        res = classify_human_image_boxes(
            person_dets=[{"xyxy": [50, 100, 250, 600], "conf": 0.38}],
            animal_dets=[],
            img_w=1000,
            img_h=1000,
            person_conf_keep=0.45,
        )
        self.assertEqual(res["bucket"], BUCKET_C)

    def test_bucket_d_ambiguous_animal_discarded(self):
        # Non-overlapping gray-zone animal (0.30 <= conf < 0.55) -> Bucket D
        res = classify_human_image_boxes(
            person_dets=[{"xyxy": [50, 100, 250, 600], "conf": 0.85}],
            animal_dets=[{"xyxy": [650, 450, 850, 750], "conf": 0.42, "cls": 2}],
            img_w=1000,
            img_h=1000,
        )
        self.assertEqual(res["bucket"], BUCKET_D)

    def test_tiny_box_filtered(self):
        # Box smaller than 0.05% area is ignored -> Bucket C
        res = classify_human_image_boxes(
            person_dets=[{"xyxy": [10, 10, 20, 20], "conf": 0.90}],
            animal_dets=[],
            img_w=1000,
            img_h=1000,
            min_box_area=0.0005,
        )
        self.assertEqual(res["bucket"], BUCKET_C)

    def test_yolo_line_and_label_writer(self):
        line = xyxy_to_yolo_line(1, [100, 200, 300, 600], 1000, 1000)
        self.assertEqual(line, "1 0.200000 0.400000 0.200000 0.400000")
        with tempfile.TemporaryDirectory() as td:
            lbl_dir = Path(td) / "labels"
            recs = [
                {
                    "image": "/tmp/a.jpg",
                    "w": 1000,
                    "h": 1000,
                    "is_ir": False,
                    "bucket": BUCKET_A,
                    "max_person_conf": 0.8,
                    "person_boxes": [{"xyxy": [100, 200, 300, 600], "conf": 0.8}],
                    "animal_boxes": [],
                },
                {
                    "image": "/tmp/b.jpg",
                    "w": 1000,
                    "h": 1000,
                    "is_ir": True,
                    "bucket": BUCKET_B,
                    "max_person_conf": 0.7,
                    "person_boxes": [{"xyxy": [100, 200, 300, 600], "conf": 0.7}],
                    "animal_boxes": [{"xyxy": [600, 400, 900, 800], "conf": 0.75}],
                },
                {
                    "image": "/tmp/c.jpg",
                    "w": 1000,
                    "h": 1000,
                    "is_ir": True,
                    "bucket": BUCKET_C,
                    "max_person_conf": 0.2,
                    "person_boxes": [],
                    "animal_boxes": [],
                },
            ]
            stats = write_yolo_labels(recs, lbl_dir, include_bucket_b=True)
            self.assertEqual(stats, {"written_A": 1, "written_B": 1})
            self.assertTrue((lbl_dir / "a.txt").is_file())
            self.assertTrue((lbl_dir / "b.txt").is_file())
            self.assertFalse((lbl_dir / "c.txt").exists())
            b_lines = (lbl_dir / "b.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(b_lines), 2)
            self.assertTrue(b_lines[0].startswith("1 "))
            self.assertTrue(b_lines[1].startswith("0 "))
            summary = summarize_records(recs)
            self.assertEqual(summary["accepted_AB_count"], 2)

    def test_merge_autolabel_rescue_promotes_only_bucket_c(self):
        base = [
            {"image": "/tmp/a.jpg", "bucket": BUCKET_A, "is_ir": False, "person_boxes": [{"xyxy": [0, 0, 10, 10], "conf": 0.9}]},
            {"image": "/tmp/c_ir.jpg", "bucket": BUCKET_C, "is_ir": True, "person_boxes": []},
            {"image": "/tmp/c_still.jpg", "bucket": BUCKET_C, "is_ir": False, "person_boxes": []},
        ]
        rescue = [
            {"image": "/tmp/c_ir.jpg", "bucket": BUCKET_A, "is_ir": True, "person_boxes": [{"xyxy": [10, 10, 90, 90], "conf": 0.72}]},
            {"image": "/tmp/c_still.jpg", "bucket": BUCKET_C, "is_ir": False, "person_boxes": []},
        ]
        merged, stats = merge_autolabel_rescue(base, rescue, rescue_tag="mdv6_rescue")
        self.assertEqual(stats, {"rescued_total": 1, "rescued_day": 0, "rescued_ir": 1})
        self.assertEqual(merged[0]["teacher"], "yolo11x")
        self.assertEqual(merged[1]["bucket"], BUCKET_A)
        self.assertEqual(merged[1]["teacher"], "mdv6_rescue")
        self.assertEqual(merged[2]["bucket"], BUCKET_C)


class TestStage1DatasetBuilder(unittest.TestCase):
    def test_build_stage1_zero_copy_and_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frozen = root / "frozen"
            (frozen / "images" / "train").mkdir(parents=True)
            (frozen / "images" / "test").mkdir(parents=True)
            (frozen / "labels" / "train").mkdir(parents=True)
            (frozen / "labels" / "test").mkdir(parents=True)

            # classes.json with class 46 = 人类
            (frozen / "classes.json").write_text(
                json.dumps({"classes": [{"id": 0, "species": "野猪"}, {"id": 46, "species": "人类"}]}),
                encoding="utf-8",
            )
            # Create 3 frozen train images (animal, human, empty) and 1 archive test image
            for rel in ("images/train/ani1.jpg", "images/train/hum1.jpg", "images/train/emp1.jpg", "images/test/arc1.jpg"):
                (frozen / rel).write_bytes(b"jpg")
            (frozen / "labels/train/ani1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            (frozen / "labels/train/hum1.txt").write_text("46 0.4 0.5 0.1 0.3\n", encoding="utf-8")
            (frozen / "labels/train/emp1.txt").write_text("", encoding="utf-8")
            (frozen / "labels/test/arc1.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

            (frozen / "train.txt").write_text(
                "images/train/ani1.jpg\nimages/train/hum1.jpg\nimages/train/emp1.jpg\n", encoding="utf-8"
            )
            (frozen / "test-archive.txt").write_text("images/test/arc1.jpg\n", encoding="utf-8")

            # Human train + test (include 1 colliding stem 'htest1' to test anti-leakage!)
            h_tr = root / "human" / "train" / "images"
            h_te = root / "human" / "test" / "images"
            h_tr.mkdir(parents=True)
            h_te.mkdir(parents=True)
            (h_tr / "h1.jpg").write_bytes(b"jpg")
            (h_tr / "htest1.jpg").write_bytes(b"jpg")
            (h_te / "htest1.jpg").write_bytes(b"jpg")

            recs_path = root / "human_records.jsonl.gz"
            write_jsonl_gz(
                recs_path,
                [
                    {
                        "image": str(h_tr / "h1.jpg"),
                        "w": 1000,
                        "h": 1000,
                        "bucket": BUCKET_A,
                        "person_boxes": [{"xyxy": [100, 100, 300, 500], "conf": 0.85}],
                        "animal_boxes": [],
                    },
                    {
                        "image": str(h_tr / "htest1.jpg"),
                        "w": 1000,
                        "h": 1000,
                        "bucket": BUCKET_A,
                        "person_boxes": [{"xyxy": [100, 100, 300, 500], "conf": 0.85}],
                        "animal_boxes": [],
                    },
                ],
            )

            # Empty train + test
            e_tr = root / "empty" / "train" / "images"
            e_te = root / "empty" / "test" / "images"
            e_tr.mkdir(parents=True)
            e_te.mkdir(parents=True)
            (e_tr / "e1.jpg").write_bytes(b"jpg")
            (e_te / "etest1.jpg").write_bytes(b"jpg")

            out_dir = root / "stage1_out"
            args = argparse.Namespace(
                frozen=str(frozen),
                out_dir=str(out_dir),
                human_autolabel_records=str(recs_path),
                human_test_dir=str(h_te),
                human_test_autolabel_records="",
                empty_train_dir=str(e_tr),
                empty_test_dir=str(e_te),
                human_repeat=2,
                include_bucket_b=True,
                workers=2,
                seed=42,
            )
            build_stage1_dataset(args)

            # Verify zero-copy symlink & remapped classes
            self.assertTrue((out_dir / "frozen_2cls" / "images").is_symlink())
            self.assertEqual(
                (out_dir / "frozen_2cls" / "labels" / "train" / "ani1.txt").read_text(encoding="utf-8").strip(),
                "0 0.5 0.5 0.2 0.2",
            )
            self.assertEqual(
                (out_dir / "frozen_2cls" / "labels" / "train" / "hum1.txt").read_text(encoding="utf-8").strip(),
                "1 0.4 0.5 0.1 0.3",
            )
            stats = json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["train"]["human_leaked_skipped"], 1)
            self.assertEqual(stats["train"]["human_unique_accepted"], 1)
            self.assertEqual(stats["train"]["human_effective_entries"], 2)
            self.assertEqual(stats["train"]["extra_empty_added"], 1)
            self.assertEqual(stats["train"]["total_entries"], 3 + 1 + 2)
            self.assertTrue((out_dir / "dataset.yaml").is_file())


class TestStage2ExtraPersonClass(unittest.TestCase):
    def test_stage2_433_extra_person_head_and_loss(self):
        import torch
        from pbiomon_stage2_model import Stage2MultiTaskLoss, build_stage2_from_registry
        from pbiomon_train_stage2 import sample_balanced_epoch_indices

        registry = [
            {"id": 0, "name": "野猪", "species": "野猪", "gender": "无法区分", "age": "无法区分"},
            {"id": 1, "name": "野猪成体", "species": "野猪", "gender": "无法区分", "age": "成体"},
            {"id": 2, "name": "红腹锦鸡雄性成体", "species": "红腹锦鸡", "gender": "雄性", "age": "成体"},
        ]
        m = build_stage2_from_registry(registry, backbone_name="resnet18-tiny", pretrained=False, num_extra_classes=2)
        self.assertEqual(m.nc_sp, 2)
        self.assertEqual(m.bg_class_id, 2)
        self.assertEqual(m.person_class_id, 3)
        self.assertEqual(tuple(m.sp_weight.shape), (4, m.embed_dim))
        m.set_priors({"0": 100, "1": 10}, [1.0, 1.0, 1.0])
        # BG and Person priors remain 0.0
        self.assertAlmostEqual(float(m.sp_log_prior[2]), 0.0, places=6)
        self.assertAlmostEqual(float(m.sp_log_prior[3]), 0.0, places=6)

        x = torch.randn(4, 3, 64, 64)
        meta = torch.zeros(4, 5)
        out = m(x, meta)
        self.assertEqual(tuple(out["sp_logits"].shape), (4, 4))
        probs = m.predict_probs(x, meta)
        self.assertIn("p_person", probs)
        self.assertEqual(tuple(probs["p_person"].shape), (4,))

        crit = Stage2MultiTaskLoss(m)
        loss, metrics = crit(
            out,
            target_sp=torch.tensor([0, 1, 2, 3], dtype=torch.long),
            target_g=torch.tensor([0, 1, 0, 0], dtype=torch.long),
            target_a=torch.tensor([1, 1, 0, 0], dtype=torch.long),
        )
        loss.backward()
        self.assertGreater(metrics["loss_total"], 0.0)

        # Balanced 3-pool sampler
        pos = [{"sp_id": 0}, {"sp_id": 1}]
        neg = [{"sp_id": 2}]
        per = [{"sp_id": 3}]
        idxs = sample_balanced_epoch_indices(
            pos, neg, samples_per_epoch=100, bg_ratio=0.10, sqrt_power=0.5, seed=0, epoch=1,
            person_items=per, person_ratio=0.06,
        )
        self.assertEqual(len(idxs), 100)
        self.assertEqual(sum(1 for pool, _ in idxs if pool == 1), 10)
        self.assertEqual(sum(1 for pool, _ in idxs if pool == 2), 6)

    def test_stage1_v2_defaults_safe_adamw_warmup_bias_lr(self):
        import pbiomon_train_stage1_v2 as s1
        old_argv = sys.argv
        try:
            sys.argv = ["pbiomon_train_stage1_v2.py", "train", "--data", "d.yaml", "--weights", "w.pt", "--project", "p"]
            parsed = s1.parse_args()
            self.assertEqual(parsed.warmup_bias_lr, 0.0)
            self.assertLessEqual(parsed.warmup_bias_lr, parsed.lr0)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
