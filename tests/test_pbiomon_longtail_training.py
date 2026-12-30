import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from pbiomon_build_rfs_split import build_rfs_split, compute_class_repeat_factors
from pbiomon_rare_copypaste import (
    DAY_COLOR,
    NIGHT_IR,
    classify_modality,
    generate_rare_copypaste,
    select_rare_and_attr_targets,
)
from pbiomon_serial_train import SerialTraining
from pbiomon_train import (
    build_archive_subset_dataset,
    checksum,
    compute_bucket_metrics,
    compute_head_bias_health,
    default_close_mosaic,
    preserve_legacy_head,
    should_run_full_eval,
    strategy_training_options,
    verify_derived_train_manifest,
    write_json,
)


HAS_CV2 = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
HAS_TORCH_ULTRALYTICS = (
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("ultralytics") is not None
)


def _create_mini_frozen_dataset(root: Path, *, with_real_images: bool = False):
    """Create a self-consistent sealed mini dataset for unit tests."""
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("images/train", "images/test", "labels/train", "labels/test"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    classes = [
        {"id": 0, "name": "人类", "species": "人类", "gender": None, "age": None},
        {"id": 1, "name": "稀缺白天物种成体", "species": "稀缺白天物种", "gender": None, "age": "成体"},
        {"id": 2, "name": "稀缺夜间物种成体", "species": "稀缺夜间物种", "gender": None, "age": "成体"},
        {"id": 3, "name": "常规物种成体", "species": "常规物种", "gender": None, "age": "成体"},
        {"id": 4, "name": "头部物种成体", "species": "头部物种", "gender": None, "age": "成体"},
    ]

    if with_real_images:
        import cv2
        import numpy as np

        def save_img(path: Path, is_day: bool, seed_val: int):
            rng = np.random.default_rng(seed_val)
            if is_day:
                # Vivid colorful daytime scene (high chroma)
                arr = np.zeros((320, 480, 3), dtype=np.uint8)
                arr[:, :, 0] = rng.integers(20, 70, size=(320, 480), dtype=np.uint8)
                arr[:, :, 1] = rng.integers(120, 210, size=(320, 480), dtype=np.uint8)
                arr[:, :, 2] = rng.integers(40, 120, size=(320, 480), dtype=np.uint8)
                # Distinct foreground patch in center
                arr[80:220, 140:300, 2] = 220
                arr[80:220, 140:300, 1] = 80
            else:
                # Monochrome infrared night scene (near-zero chroma)
                gray = rng.integers(50, 110, size=(320, 480), dtype=np.uint8)
                gray[90:210, 160:290] = 210
                arr = np.stack([gray, gray, gray], axis=2)
            assert cv2.imwrite(str(path), arr)
    else:
        def save_img(path: Path, is_day: bool, seed_val: int):
            path.write_bytes(f"dummy-image-{is_day}-{seed_val}".encode())

    # Specs: (split, key, is_day, boxes[(cid, cx, cy, w, h)])
    specs = [
        ("train", "tr_rare_day_1", True, [(1, 0.45, 0.45, 0.30, 0.40)]),
        ("train", "tr_rare_day_2", True, [(1, 0.50, 0.50, 0.28, 0.36)]),
        ("train", "tr_rare_ir_1", False, [(2, 0.47, 0.47, 0.26, 0.35)]),
        ("train", "tr_common_1", True, [(3, 0.50, 0.50, 0.30, 0.30)]),
        ("train", "tr_head_1", True, [(4, 0.50, 0.50, 0.30, 0.30)]),
        ("train", "tr_bg_day_1", True, []),
        ("train", "tr_bg_day_2", True, []),
        ("train", "tr_bg_ir_1", False, []),
        ("train", "tr_bg_ir_2", False, []),
        # Held-out test samples (must NEVER leak into RFS or Copy-Paste)
        ("test", "te_rare_day_leak_check", True, [(1, 0.50, 0.50, 0.30, 0.30)]),
        ("test", "te_bg_leak_check", False, []),
    ]

    manifest_rows = []
    train_list, test_list = [], []
    for idx, (split, key, is_day, boxes) in enumerate(specs):
        img_rel = f"images/{split}/{key}.jpg"
        lbl_rel = f"labels/{split}/{key}.txt"
        img_path = root / img_rel
        lbl_path = root / lbl_rel
        save_img(img_path, is_day, idx + 1)
        lbl_text = "".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in boxes)
        lbl_path.write_text(lbl_text, encoding="utf-8")
        manifest_rows.append({
            "key": key,
            "split": split,
            "origin": "legacy",
            "group_id": f"grp_{key}",
            "image": img_rel,
            "image_sha256": checksum(img_path),
            "label": lbl_rel,
            "label_sha256": checksum(lbl_path),
            "class_ids": sorted({c for c, *_ in boxes}),
        })
        if split == "train":
            train_list.append("./" + img_rel)
        else:
            test_list.append("./" + img_rel)

    write_json(root / "classes.json", classes)
    # Use realistic class counts (head class 4 has 5000, common class 3 has 50, rare classes 1 & 2 have 2 & 1)
    write_json(root / "class-counts.json", {
        "train": {"images": {"1": 2, "2": 1, "3": 50, "4": 5000}, "boxes": {"1": 2, "2": 1, "3": 50, "4": 5000}},
        "test": {"images": {"1": 1}, "boxes": {"1": 1}},
    })
    (root / "train.txt").write_text("\n".join(train_list) + "\n", encoding="utf-8")
    (root / "test.txt").write_text("\n".join(test_list) + "\n", encoding="utf-8")
    write_json(root / "data.yaml", {
        "path": str(root),
        "train": "train.txt",
        "val": "test.txt",
        "test": "test.txt",
        "names": [c["name"] for c in classes],
    })
    with gzip.open(root / "manifest.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in manifest_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    files = {
        name: checksum(root / name)
        for name in ("data.yaml", "classes.json", "class-counts.json", "manifest.jsonl.gz", "train.txt", "test.txt")
    }
    write_json(root / "receipt.json", {
        "purpose": "comparison",
        "status": "frozen",
        "split_policy": "small_class_train_test",
        "split_sizes": {"train": len(train_list), "test": len(test_list)},
        "train_sources": {"legacy": len(train_list), "archive_photo": 1, "archive_video": 0},
        "files": files,
    })
    return root


class TestTrainingPolicyAndMetrics(unittest.TestCase):
    def test_strategy_options_defaults_and_overrides(self):
        base = {
            "epochs": 60,
            "batch": 288,
            "nbs": 288,
            "lr0": 0.01,
            "workers": 2,
            "seed": 0,
            "strategy_overrides": {
                "A": {"epochs": 30, "lr0": 0.002, "close_mosaic": 5},
                "C": {"epochs": 80, "lr0": 0.01},
            },
        }
        opt_a = strategy_training_options(base, "A")
        self.assertEqual(opt_a["optimizer"], "SGD")
        self.assertEqual(opt_a["epochs"], 30)
        self.assertAlmostEqual(opt_a["lr0"], 0.002)
        self.assertEqual(opt_a["warmup_bias_lr"], 0.0)
        self.assertTrue(opt_a["cos_lr"])
        self.assertEqual(opt_a["close_mosaic"], 5)
        self.assertEqual(opt_a["erasing"], 0.0)

        opt_b = strategy_training_options(base, "B")
        self.assertEqual(opt_b["optimizer"], "SGD")
        self.assertEqual(opt_b["epochs"], 60)
        self.assertEqual(opt_b["close_mosaic"], 9)

        opt_c = strategy_training_options(base, "C")
        self.assertEqual(opt_c["epochs"], 80)
        self.assertEqual(opt_c["close_mosaic"], 10)

    def test_adamw_warmup_bias_lr_guardrail(self):
        unsafe = {"optimizer": "AdamW", "epochs": 20, "lr0": 0.0003, "warmup_bias_lr": 0.1}
        with self.assertRaises(ValueError):
            strategy_training_options(unsafe, "A")

        safe = {"optimizer": "AdamW", "epochs": 20, "lr0": 0.0003, "warmup_bias_lr": 0.0}
        resolved = strategy_training_options(safe, "A")
        self.assertEqual(resolved["optimizer"], "AdamW")
        self.assertEqual(resolved["warmup_bias_lr"], 0.0)
        self.assertTrue(resolved["protected_adamw"])
        self.assertFalse(resolved["free_bias"])
        self.assertEqual(default_close_mosaic(4), 0)
        self.assertEqual(default_close_mosaic(20), 3)

    def test_v3_attr_film_and_free_bias_options(self):
        cfg = {
            "optimizer": "AdamW",
            "epochs": 80,
            "lr0": 0.0005,
            "warmup_bias_lr": 0.0,
            "attr_head": True,
            "use_film": True,
            "c_attr": 96,
            "sp_emb_dim": 64,
            "free_bias": True,
            "erasing": 0.35,
            "mixup": 0.05,
            "degrees": 5.0,
            "select_on_archive": True,
        }
        resolved = strategy_training_options(cfg, "B")
        self.assertTrue(resolved["attr_head"])
        self.assertTrue(resolved["use_film"])
        self.assertEqual(resolved["c_attr"], 96)
        self.assertEqual(resolved["sp_emb_dim"], 64)
        self.assertTrue(resolved["free_bias"])
        self.assertFalse(resolved["protected_adamw"])
        self.assertAlmostEqual(resolved["erasing"], 0.35)
        self.assertAlmostEqual(resolved["mixup"], 0.05)
        self.assertAlmostEqual(resolved["degrees"], 5.0)
        self.assertTrue(resolved["select_on_archive"])
        self.assertFalse(resolved["film_v4"])
        self.assertTrue(resolved["deterministic"])
        self.assertTrue(resolved["find_unused_parameters"])
        self.assertEqual(resolved["legacy_eval_interval"], 1)

    def test_v4_options_and_tiered_eval_helpers(self):
        cfg = {
            "optimizer": "AdamW",
            "epochs": 80,
            "lr0": 0.001,
            "warmup_bias_lr": 0.0,
            "attr_head": True,
            "use_film": True,
            "film_v4": True,
            "c_attr": 128,
            "sp_emb_dim": 64,
            "free_bias": True,
            "erasing": 0.0,
            "mixup": 0.05,
            "hsv_s": 0.5,
            "close_mosaic": 12,
            "deterministic": False,
            "legacy_eval_interval": 5,
        }
        resolved = strategy_training_options(cfg, "B")
        self.assertTrue(resolved["film_v4"])
        self.assertEqual(resolved["c_attr"], 128)
        self.assertAlmostEqual(resolved["cls_gender"], 0.30)
        self.assertAlmostEqual(resolved["cls_age"], 0.30)
        self.assertAlmostEqual(resolved["attr_known_weight"], 0.35)
        self.assertAlmostEqual(resolved["age_balance_power"], 0.25)
        self.assertAlmostEqual(resolved["erasing"], 0.0)
        self.assertAlmostEqual(resolved["hsv_s"], 0.5)
        self.assertFalse(resolved["deterministic"])
        self.assertFalse(resolved["find_unused_parameters"])
        self.assertTrue(resolved["nccl_async_error_handling"])
        self.assertEqual(resolved["legacy_eval_interval"], 5)

        self.assertFalse(should_run_full_eval(1, 80, 5))
        self.assertFalse(should_run_full_eval(4, 80, 5))
        self.assertTrue(should_run_full_eval(5, 80, 5))
        self.assertTrue(should_run_full_eval(80, 80, 5))
        self.assertTrue(should_run_full_eval(1, 80, 1))

        if HAS_CV2:
            import numpy as np
            from types import SimpleNamespace

            full_ds = SimpleNamespace(
                im_files=["/tmp/arch_1.jpg", "/tmp/legacy_1.jpg", "/tmp/arch_2.jpg", "/tmp/legacy_2.jpg", "/tmp/arch_3.jpg"],
                labels=[{"id": i} for i in range(5)],
                npy_files=[None] * 5,
                ni=5,
                ims=[None] * 5,
                im_hw0=[None] * 5,
                im_hw=[None] * 5,
                buffer=[],
                rect=True,
                batch_size=2,
                batch=np.array([0, 0, 1, 1, 2]),
                batch_shapes=np.array([[384, 640], [480, 640], [640, 640]]),
            )
            sub = build_archive_subset_dataset(full_ds)
            self.assertIsNotNone(sub)
            self.assertEqual(sub.ni, 3)
            self.assertEqual([Path(p).name for p in sub.im_files], ["arch_1.jpg", "arch_2.jpg", "arch_3.jpg"])
            self.assertEqual(sub.batch.tolist(), [0, 0, 1])
            self.assertEqual(sub.batch_shapes.tolist(), [[480, 640], [640, 640]])

    def test_v5_options_and_imgsz_validation(self):
        cfg = {
            "optimizer": "AdamW",
            "epochs": 15,
            "imgsz": 800,
            "lr0": 0.0002,
            "lrf": 0.05,
            "warmup_epochs": 1.0,
            "warmup_bias_lr": 0.0,
            "mosaic": 0.5,
            "mixup": 0.0,
            "close_mosaic": 5,
            "erasing": 0.0,
            "hsv_s": 0.5,
            "attr_head": True,
            "use_film": True,
            "film_v4": True,
            "free_bias": True,
            "camera_trap_aug": True,
            "watermark_mask": True,
            "watermark_mask_prob": 0.35,
            "watermark_margin": 0.08,
            "attr_dropout": 0.1,
            "attr_label_smoothing": 0.05,
            "legacy_eval_interval": 15,
            "deterministic": False,
        }
        resolved = strategy_training_options(cfg, "B")
        self.assertEqual(resolved["imgsz"], 800)
        self.assertTrue(resolved["camera_trap_aug"])
        self.assertTrue(resolved["watermark_mask"])
        self.assertAlmostEqual(resolved["watermark_mask_prob"], 0.35)
        self.assertAlmostEqual(resolved["watermark_margin"], 0.08)
        self.assertAlmostEqual(resolved["attr_dropout"], 0.1)
        self.assertAlmostEqual(resolved["attr_label_smoothing"], 0.05)
        self.assertTrue(resolved["close_camera_trap_on_close_mosaic"])

        bad = dict(cfg, imgsz=650)
        with self.assertRaises(ValueError):
            strategy_training_options(bad, "B")
        with self.assertRaises(ValueError):
            strategy_training_options(dict(cfg, attr_dropout=0.9), "B")
        with self.assertRaises(ValueError):
            strategy_training_options(dict(cfg, attr_label_smoothing=0.6), "B")

    def test_bucket_metrics_computation(self):
        # 4 classes spanning tail<10 (id=1), rare_10_19 (id=2), common (id=3), frequent (id=4)
        train_counts = {"1": 3, "2": 15, "3": 200, "4": 5000}
        ap_idx = [1, 2, 3, 4]
        ap50 = [0.10, 0.30, 0.50, 0.90]
        ap95 = [0.05, 0.20, 0.40, 0.80]
        prec = [0.20, 0.40, 0.60, 0.85]
        rec = [0.02, 0.25, 0.55, 0.88]
        nt_per_class = [0, 2, 5, 10, 100]

        buckets = compute_bucket_metrics(ap_idx, ap50, ap95, prec, rec, nt_per_class, train_counts)
        self.assertAlmostEqual(buckets["all"]["mAP50-95"], (0.05 + 0.20 + 0.40 + 0.80) / 4, places=6)
        self.assertEqual(buckets["main_ge10"]["classes"], 3)
        self.assertAlmostEqual(buckets["main_ge10"]["mAP50-95"], (0.20 + 0.40 + 0.80) / 3, places=6)
        self.assertEqual(buckets["main_ge20"]["classes"], 2)
        self.assertAlmostEqual(buckets["main_ge20"]["mAP50-95"], (0.40 + 0.80) / 2, places=6)
        self.assertAlmostEqual(buckets["frequent"]["mAP50-95"], 0.80, places=6)
        self.assertAlmostEqual(buckets["common"]["mAP50-95"], 0.40, places=6)
        self.assertAlmostEqual(buckets["rare_10_19"]["mAP50-95"], 0.20, places=6)
        self.assertAlmostEqual(buckets["tail_lt10"]["mAP50-95"], 0.05, places=6)
        expected_w95 = (0.05 * 2 + 0.20 * 5 + 0.40 * 10 + 0.80 * 100) / (2 + 5 + 10 + 100)
        self.assertAlmostEqual(buckets["weighted"]["mAP50-95"], expected_w95, places=6)

    @unittest.skipUnless(HAS_TORCH_ULTRALYTICS, "requires torch and ultralytics")
    def test_preserve_legacy_head_and_bias_health(self):
        import torch
        from ultralytics.nn.tasks import DetectionModel

        old_model = DetectionModel(cfg="yolo11n.yaml", nc=10, verbose=False)
        new_model = DetectionModel(cfg="yolo11n.yaml", nc=15, verbose=False)
        with torch.no_grad():
            for br in old_model.model[-1].cv3:
                br[-1].bias.fill_(-12.9)

        levels = preserve_legacy_head(new_model, old_model, 10, 15, new_weight_std=0.01, seed=42)
        self.assertEqual(levels, 3)
        for old_br, new_br in zip(old_model.model[-1].cv3, new_model.model[-1].cv3):
            self.assertTrue(torch.equal(new_br[-1].weight[:10], old_br[-1].weight))
            self.assertTrue(torch.equal(new_br[-1].bias[:10], old_br[-1].bias))
            added_w = new_br[-1].weight[10:].detach().float()
            added_b = new_br[-1].bias[10:].detach().float()
            self.assertLess(float(added_w.std()), 0.03)
            self.assertAlmostEqual(float(added_b.mean()), -12.9, places=3)

        train_counts = {str(i): 3 for i in range(5)}
        train_counts.update({str(i): 20000 for i in range(5, 10)})
        healthy = compute_head_bias_health(new_model, train_counts, legacy_class_count=10)
        self.assertFalse(healthy["collapse_warning"])
        self.assertIn("added_classes", healthy["groups"])
        self.assertAlmostEqual(healthy["groups"]["train_1_10"]["mean"], -12.9, places=2)

        with torch.no_grad():
            for br in new_model.model[-1].cv3:
                br[-1].bias[:5].fill_(-17.5)
        collapsed = compute_head_bias_health(new_model, train_counts, legacy_class_count=10)
        self.assertTrue(collapsed["collapse_warning"])
        self.assertLess(collapsed["groups"]["train_1_10"]["mean"], -17.0)


class TestRFSSplitBuilder(unittest.TestCase):
    def test_rfs_factors_and_deterministic_build(self):
        factors = compute_class_repeat_factors({"1": 2, "2": 1, "3": 50, "4": 5000}, threshold=80, max_repeat=5)
        self.assertEqual(factors[1], 5)
        self.assertEqual(factors[2], 5)
        self.assertEqual(factors[3], 1)
        self.assertEqual(factors[4], 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = _create_mini_frozen_dataset(root / "frozen", with_real_images=False)
            out1 = root / "rfs_1"
            out2 = root / "rfs_2"
            r_path1, r1 = build_rfs_split(frozen, out1, threshold=80, max_repeat=5, seed=7)
            r_path2, r2 = build_rfs_split(frozen, out2, threshold=80, max_repeat=5, seed=7)

            # Base train has 9 images: 3 rare (each repeated 5x -> +12 extra), 2 normal (1x), 4 bg (1x)
            self.assertEqual(r1["base_train_images"], 9)
            self.assertEqual(r1["base_background_images"], 4)
            self.assertEqual(r1["rfs_extra_entries"], 12)
            self.assertEqual(r1["total_train_entries"], 21)
            self.assertEqual(r1["train_manifest_sha256"], r2["train_manifest_sha256"])

            lines = (out1 / "train-rfs.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 21)
            self.assertTrue(all("te_rare_day_leak_check" not in l and "te_bg_leak_check" not in l for l in lines))
            # Background images appear exactly once each
            self.assertEqual(sum(1 for l in lines if "tr_bg_day_1.jpg" in l), 1)
            self.assertEqual(sum(1 for l in lines if "tr_rare_ir_1.jpg" in l), 5)

            # Verify pbiomon_train hook accepts valid receipt and rejects tampering
            dataset_sha = checksum(frozen / "receipt.json")
            m_file, count, _ = verify_derived_train_manifest(
                {"receipt": str(r_path1), "sha256": checksum(r_path1)}, dataset_sha
            )
            self.assertEqual(m_file, (out1 / "train-rfs.txt").resolve())
            self.assertEqual(count, 21)
            with self.assertRaises(ValueError):
                verify_derived_train_manifest(
                    {"receipt": str(r_path1), "sha256": checksum(r_path1)}, "0" * 64
                )

    def test_serial_training_discovers_derived_sync_dirs_for_two_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "v2"
            frozen = _create_mini_frozen_dataset(root / "frozen", with_real_images=False)
            rfs_a_dir = root / "serial-training" / "derived" / "rfs_a"
            rfs_bc_dir = root / "serial-training" / "derived" / "rfs_bc"
            r_a, _ = build_rfs_split(frozen, rfs_a_dir, threshold=80, max_repeat=5, seed=0)
            r_bc, _ = build_rfs_split(frozen, rfs_bc_dir, threshold=200, max_repeat=8, seed=0)

            cfg_path = root / "config.json"
            write_json(cfg_path, {
                "root": str(root),
                "node": "image2",
                "nodes": {
                    "image2": {"fast": "10.252.1.52", "management": "10.253.1.52"},
                    "image3": {"fast": "10.252.1.53", "management": "10.253.1.53"},
                },
                "training": {
                    "gpus": 16,
                    "local_gpus": 8,
                    "batch": 192,
                    "nbs": 192,
                    "epochs": 60,
                    "optimizer": "SGD",
                    "lr0": 0.01,
                    "warmup_bias_lr": 0.0,
                    "strategy_overrides": {
                        "A": {
                            "epochs": 30,
                            "lr0": 0.002,
                            "train_manifest": {"receipt": str(r_a), "sha256": checksum(r_a)},
                        },
                        "B": {"train_manifest": {"receipt": str(r_bc), "sha256": checksum(r_bc)}},
                        "C": {"train_manifest": {"receipt": str(r_bc), "sha256": checksum(r_bc)}},
                    },
                },
            })
            fleet = SerialTraining(cfg_path)
            self.assertEqual(fleet.world, 16)
            self.assertEqual(fleet.strategies, ("A", "B", "C"))
            dirs = fleet.derived_sync_dirs()
            self.assertEqual(
                dirs,
                [
                    Path("serial-training/derived/rfs_a"),
                    Path("serial-training/derived/rfs_bc"),
                ],
            )

            # Custom strategies subset (e.g. V3 running only strategy B)
            cfg_b = root / "config_b.json"
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_data["strategies"] = ["B"]
            write_json(cfg_b, cfg_data)
            fleet_b = SerialTraining(cfg_b)
            self.assertEqual(fleet_b.strategies, ("B",))
            self.assertEqual(fleet_b.derived_sync_dirs(), [Path("serial-training/derived/rfs_bc")])

            cfg_bad = root / "config_bad.json"
            cfg_data["strategies"] = ["Z"]
            write_json(cfg_bad, cfg_data)
            with self.assertRaises(ValueError):
                SerialTraining(cfg_bad)

    def test_species_level_rfs_aggregates_same_species_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = _create_mini_frozen_dataset(root / "frozen", with_real_images=False)
            # Rewrite classes.json so class 1 and class 4 share one species -> species count = 5002 (no repeat!)
            classes = json.loads((frozen / "classes.json").read_text(encoding="utf-8"))
            classes[1]["species"] = "头部物种"
            classes[1]["gender"] = "雄性"
            write_json(frozen / "classes.json", classes)
            receipt = json.loads((frozen / "receipt.json").read_text(encoding="utf-8"))
            receipt["files"]["classes.json"] = checksum(frozen / "classes.json")
            write_json(frozen / "receipt.json", receipt)

            _, r_cls = build_rfs_split(frozen, root / "rfs_cls", threshold=80, max_repeat=5, seed=0, species_level=False)
            _, r_sp = build_rfs_split(frozen, root / "rfs_sp", threshold=80, max_repeat=5, seed=0, species_level=True)
            self.assertFalse(r_cls["params"]["species_level"])
            self.assertTrue(r_sp["params"]["species_level"])
            # Under class-level RFS, class 1 (2 imgs) repeats 5x (+8 extra on 2 imgs).
            # Under species-level RFS, class 1 shares species with class 4 (5002 imgs), so only class 2 repeats 5x (+4 extra).
            self.assertEqual(r_cls["rfs_extra_entries"], 12)
            self.assertEqual(r_sp["rfs_extra_entries"], 4)


@unittest.skipUnless(HAS_CV2, "requires opencv-python and numpy")
class TestRareCopyPasteAndPipeline(unittest.TestCase):
    def test_modality_aligned_copypaste_and_rfs_merge(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = _create_mini_frozen_dataset(root / "frozen", with_real_images=True)

            day_img = cv2.imread(str(frozen / "images/train/tr_bg_day_1.jpg"), cv2.IMREAD_COLOR)
            ir_img = cv2.imread(str(frozen / "images/train/tr_bg_ir_1.jpg"), cv2.IMREAD_COLOR)
            self.assertEqual(classify_modality(day_img), DAY_COLOR)
            self.assertEqual(classify_modality(ir_img), NIGHT_IR)

            cp_out = root / "copypaste"
            cp_receipt_path, cp_receipt = generate_rare_copypaste(
                frozen,
                cp_out,
                max_class_images=50,
                target_per_class=10,
                max_per_source=6,
                max_images=50,
                watermark_margin=0.08,
                mask_mode="ellipse_feather",
                output_imgsz=640,
                seed=123,
            )
            self.assertGreater(cp_receipt["generated_images"], 0)
            self.assertEqual(cp_receipt["modality_fallbacks"], 0)
            self.assertEqual(cp_receipt["rare_classes_augmented"], 2)  # classes 1 and 2 only

            with gzip.open(cp_out / "copypaste-manifest.jsonl.gz", "rt", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            self.assertEqual(len(rows), cp_receipt["generated_images"])
            for row in rows:
                # Strict train-only isolation and strict day/night modality alignment
                self.assertEqual(row["modality"], row["background_modality"])
                self.assertTrue(row["background_key"].startswith("tr_bg_"))
                for inst in row["instances"]:
                    self.assertTrue(inst["source_key"].startswith("tr_rare_"))
                    self.assertIn(inst["class_id"], (1, 2))
                img_file = cp_out / row["image"]
                lbl_file = cp_out / row["label"]
                decoded = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                h, w = decoded.shape[:2]
                for line in lbl_file.read_text(encoding="utf-8").splitlines():
                    cid, cx, cy, bw, bh = line.split()
                    cy_f, bh_f = float(cy), float(bh)
                    self.assertIn(int(cid), (1, 2))
                    # Verify watermark margin respected (allow small rounding tolerance)
                    self.assertGreaterEqual(cy_f - bh_f / 2.0, 0.07)
                    self.assertLessEqual(cy_f + bh_f / 2.0, 0.93)

            # End-to-end merge with RFS split builder + pbiomon_train manifest verifier
            rfs_out = root / "rfs_with_cp"
            rfs_receipt_path, rfs_receipt = build_rfs_split(
                frozen, rfs_out, threshold=80, max_repeat=5, seed=0, copypaste_receipt=cp_receipt_path
            )
            self.assertEqual(rfs_receipt["kind"], "rfs_plus_copypaste_train_manifest")
            self.assertEqual(rfs_receipt["copypaste_images"], cp_receipt["generated_images"])
            self.assertEqual(
                rfs_receipt["total_train_entries"],
                rfs_receipt["base_train_images"] + rfs_receipt["rfs_extra_entries"] + cp_receipt["generated_images"],
            )
            dataset_sha = checksum(frozen / "receipt.json")
            _, total_count, _ = verify_derived_train_manifest(
                {"receipt": str(rfs_receipt_path), "sha256": checksum(rfs_receipt_path)}, dataset_sha
            )
            self.assertEqual(total_count, rfs_receipt["total_train_entries"])

            # Also smoke-test grabcut mode
            gc_out = root / "copypaste_gc"
            _, gc_receipt = generate_rare_copypaste(
                frozen, gc_out, max_class_images=50, target_per_class=4, max_per_source=2,
                mask_mode="grabcut", seed=9,
            )
            self.assertGreater(gc_receipt["generated_images"], 0)

            # V5 attribute-scarce targeting + local luminance alignment
            classes_v5 = json.loads((frozen / "classes.json").read_text(encoding="utf-8"))
            classes_v5[3]["age"] = "亚成体"  # class 3 has 50 images (>= max_class_images=50, < attr_max=100)
            targets_map, attr_set = select_rare_and_attr_targets(
                classes_v5, {1: 2, 2: 1, 3: 50, 4: 5000},
                max_class_images=50, target_per_class=30,
                attr_max_class_images=100, attr_target_per_class=60,
            )
            self.assertIn(3, attr_set)
            self.assertEqual(targets_map[3], 60)
            self.assertNotIn(4, targets_map)

            write_json(frozen / "classes.json", classes_v5)
            receipt = json.loads((frozen / "receipt.json").read_text(encoding="utf-8"))
            receipt["files"]["classes.json"] = checksum(frozen / "classes.json")
            write_json(frozen / "receipt.json", receipt)
            v5_cp_out = root / "copypaste_v5"
            _, v5_cp = generate_rare_copypaste(
                frozen, v5_cp_out,
                max_class_images=50, target_per_class=10,
                attr_max_class_images=100, attr_target_per_class=54,
                local_luma_align=True, max_per_source=4, seed=11,
            )
            self.assertTrue(v5_cp["params"]["local_luma_align"])
            self.assertEqual(v5_cp["attr_scarce_classes_eligible"], 1)
            self.assertEqual(v5_cp["attr_scarce_classes_augmented"], 1)
            self.assertIn("3", v5_cp["per_class_added_images"])

    def test_v5_camera_trap_degrade_and_watermark_mask(self):
        import numpy as np
        from types import SimpleNamespace
        from pbiomon_augment import CameraTrapDegrade, CameraTrapWatermarkMask, install_camera_trap_transforms

        # 1. Watermark mask never covers a band overlapped by a GT box
        img = np.full((200, 300, 3), 120, dtype=np.uint8)
        # GT box touches top band [0, 16) -> top must stay intact, bottom [184, 200) may be masked
        inst_top_blocked = SimpleNamespace(
            bboxes=np.array([[50.0, 5.0, 150.0, 100.0]], dtype=np.float32),
            normalized=False,
            _bboxes=SimpleNamespace(format="xyxy"),
        )
        wm = CameraTrapWatermarkMask(margin_ratio=0.08, p=1.0)
        res = wm({"img": img.copy(), "instances": inst_top_blocked})
        self.assertTrue(np.all(res["img"][:16, :] == 120))  # top untouched!

        # 2. All 6 degradations preserve shape, uint8 dtype, and do not touch bboxes
        rng = np.random.default_rng(7)
        rgb = rng.integers(20, 230, size=(160, 200, 3), dtype=np.uint8)
        deg = CameraTrapDegrade(
            p_gray=1.0, p_motion_blur=1.0, p_gauss_noise=1.0,
            p_gamma=1.0, p_clahe=1.0, p_jpeg=1.0,
        )
        out = deg({"img": rgb.copy(), "instances": inst_top_blocked})
        self.assertEqual(out["img"].shape, (160, 200, 3))
        self.assertEqual(out["img"].dtype, np.uint8)
        # Grayscale step makes B==G==R (apart from tiny noise/jpeg rounding)
        self.assertLess(float(np.abs(out["img"][:, :, 0].astype(float) - out["img"][:, :, 2].astype(float)).mean()), 15.0)

        # 3. install_camera_trap_transforms disables CameraTrapDegrade when close_mosaic sets mosaic=0
        class DummyCompose:
            def __init__(self, items):
                self.transforms = list(items)

        class DummyDataset:
            def __init__(self):
                self.hyp = SimpleNamespace(mosaic=0.5)
                self.transforms = self.build_transforms(self.hyp)

            def build_transforms(self, hyp):
                return DummyCompose(["pre", "flip", "format"])

        ds = DummyDataset()
        install_camera_trap_transforms(ds, camera_trap_aug=True, watermark_mask=True, close_degrade_on_close_mosaic=True)
        self.assertEqual(ds.transforms.transforms[-1], "format")
        self.assertTrue(any(isinstance(t, CameraTrapWatermarkMask) for t in ds.transforms.transforms))
        self.assertTrue(any(isinstance(t, CameraTrapDegrade) for t in ds.transforms.transforms))

        # Rebuild as close_mosaic does (mosaic=0.0): degrade drops out, watermark stays
        closed = ds.build_transforms(SimpleNamespace(mosaic=0.0))
        self.assertTrue(any(isinstance(t, CameraTrapWatermarkMask) for t in closed.transforms))
        self.assertFalse(any(isinstance(t, CameraTrapDegrade) for t in closed.transforms))


class TestTrainingWatcher(unittest.TestCase):
    def test_watcher_formats_steps_and_epoch_eval_to_log_file(self):
        import pbiomon_watch_training as watcher

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "serial-training"
            digest = "a" * 64
            aid = "A-123456789abc"
            attempt = work / "attempts" / aid
            run_dir = work / "runs" / digest[:16] / "A"
            (attempt).mkdir(parents=True)
            (run_dir / "epoch-test-metrics").mkdir(parents=True)
            (run_dir / "weights").mkdir(parents=True)
            write_json(work / "active-attempt.json", {"id": aid, "strategy": "A", "experiment_sha256": digest, "batch": 192})

            step_row = {
                "strategy": "A", "epoch": 1, "epoch_step": 200, "steps_per_epoch": 3700, "batch": 192,
                "losses": {"train/box_loss": 1.12, "train/cls_loss": 2.34, "train/dfl_loss": 1.05},
                "lr": {"pg0": 0.0004, "pg2": 0.0002}, "imgs_per_sec": 310.5, "eta_epoch_sec": 2160.0,
                "gpu_mem_gb": 9.4,
                "head_bias_snapshot": {"train_1_10": -6.12, "added": -6.05, "gt10k": -4.2, "warning": False},
                "at": "2026-12-25T20:00:00+08:00",
            }
            (attempt / "training-metrics.jsonl").write_text(json.dumps(step_row) + "\n", encoding="utf-8")

            eval_row = {
                "strategy": "A", "epoch": 1, "images": 78289, "checkpoint_sha256": "b" * 64,
                "at": "2026-12-25T20:40:00+08:00",
                "metrics": {
                    "metrics/precision(B)": 0.72, "metrics/recall(B)": 0.65,
                    "metrics/mAP50(B)": 0.68, "metrics/mAP50-95(B)": 0.51,
                },
                "bucket_metrics": {
                    "main_ge10": {"classes": 495, "mAP50-95": 0.53, "recall": 0.66},
                    "frequent": {"mAP50-95": 0.71, "recall": 0.80},
                    "common": {"mAP50-95": 0.55, "recall": 0.64},
                    "rare_10_19": {"mAP50-95": 0.31, "recall": 0.42},
                    "tail_lt10": {"mAP50-95": 0.19, "recall": 0.25},
                    "weighted": {"mAP50": 0.79, "mAP50-95": 0.62},
                },
                "head_bias_health": {
                    "collapse_warning": False,
                    "groups": {
                        "train_1_10": {"mean": -6.2}, "train_11_50": {"mean": -5.8},
                        "added_classes": {"mean": -6.0}, "train_gt10k": {"mean": -4.1},
                    },
                },
            }
            write_json(run_dir / "epoch-test-metrics" / "epoch-000001.json", eval_row)
            write_json(run_dir / "weights" / "best_main_ge10.json", {"epoch": 1, "checkpoint_sha256": "b" * 64})

            log_file = work / "logs" / "live-progress.log"
            watcher.watch(work, None, 200, 120, False, log_file)
            text = log_file.read_text(encoding="utf-8")
            self.assertIn("[TRAIN A Ep01] | step 200/3700", text)
            self.assertIn("box_loss=1.1200", text)
            self.assertIn("bias(1-10)=-6.12/gt10k=-4.20[ok]", text)
            self.assertIn("[VAL A Ep01] 78,289 imgs", text)
            self.assertIn("NEW BEST (best_main_ge10.pt)", text)
            self.assertIn("main>=10(495c)=0.5300/0.6600", text)

            # Archive-cohort formatting (V2/V3 leak-free archive reporting)
            arch_eval = dict(eval_row)
            arch_eval["strategy"] = "B"
            arch_eval["cohort_metrics"] = {
                "archive": {
                    "images": 20245,
                    "exact_1283": {
                        "mAP50": 0.4512, "mAP50-95": 0.3601, "wAP50": 0.6789,
                        "buckets": {"main_ge10": {"classes": 320, "mAP50-95": 0.39, "recall": 0.58}},
                    },
                    "species_431": {"mAP50": 0.5910, "mAP50-95": 0.4810, "wAP50": 0.8510},
                    "attributes_at_025": {"gender_acc": 0.7812, "gender_labeled": 1200, "age_acc": 0.8920, "age_labeled": 4500},
                },
                "legacy": {
                    "images": 58044,
                    "exact_1283": {"mAP50": 0.5500, "wAP50": 0.7200},
                    "species_431": {"mAP50": 0.6500, "wAP50": 0.8800},
                },
            }
            arch_lines = "\n".join(watcher.format_epoch_eval(arch_eval, {"epoch": 1, "checkpoint_sha256": "b" * 64}))
            self.assertIn("Archive(20,245无泄露)", arch_lines)
            self.assertIn("NEW BEST (best_archive.pt)", arch_lines)
            self.assertIn("Archive Species431: sp_mAP50=0.5910", arch_lines)
            self.assertIn("GenderAcc=0.7812(1200)", arch_lines)
            self.assertIn("Legacy(58,044参考)", arch_lines)


@unittest.skipUnless(HAS_TORCH_ULTRALYTICS, "requires torch and ultralytics")
class TestAttrHeadV2AndV3(unittest.TestCase):
    def _sample_registry(self):
        return [
            {"id": 0, "name": "人类", "species": "人类", "gender": None, "age": None},
            {"id": 1, "name": "赤狐成体", "species": "赤狐", "gender": None, "age": "成体"},
            {"id": 2, "name": "赤狐雄性成体", "species": "赤狐", "gender": "雄性", "age": "成体"},
            {"id": 3, "name": "赤狐雌性成体", "species": "赤狐", "gender": "雌性", "age": "成体"},
            {"id": 4, "name": "赤狐亚成体", "species": "赤狐", "gender": None, "age": "亚成体"},
            {"id": 5, "name": "斑羚成体", "species": "斑羚", "gender": None, "age": "成体"},
        ]

    def test_v2_and_v3_film_forward_loss_and_checkpoint_roundtrip(self):
        import torch
        from ultralytics.nn.tasks import DetectionModel
        import pbiomon_attr_head as ah

        registry = self._sample_registry()
        schema = ah.build_attribute_schema(registry)
        self.assertEqual(schema["nc"], 6)
        self.assertEqual(schema["nc_sp"], 3)
        sp_counts = ah.aggregate_species_train_counts(
            {"0": 100, "1": 10, "2": 5, "3": 4, "4": 1, "5": 50}, schema["cls_to_sp"], schema["nc_sp"]
        )
        self.assertEqual(sum(sp_counts.values()), 170)

        # Duplicate tuple must raise
        bad_reg = registry + [{"id": 6, "name": "dup", "species": "斑羚", "gender": None, "age": "成体"}]
        with self.assertRaises(ValueError):
            ah.build_attribute_schema(bad_reg)

        for use_film, film_v4, free_bias, c_attr in [
            (False, False, False, 128),
            (True, False, True, 96),
            (True, True, True, 128),
        ]:
            model = DetectionModel(cfg="yolo11n.yaml", nc=6, verbose=False)
            info = ah.upgrade_model_to_attr_detect(
                model, registry, {"0": 100, "1": 10, "2": 5, "3": 4, "4": 1, "5": 50},
                total_train_images=170, seed=0,
                use_film=use_film, film_v4=film_v4, c_attr=c_attr, sp_emb_dim=64, free_bias=free_bias,
                age_balance_power=0.25 if film_v4 else 0.0,
            )
            self.assertEqual(info["nc"], 6)
            self.assertEqual(info["nc_sp"], 3)
            self.assertEqual(info["use_film"], use_film)
            self.assertEqual(info["film_v4"], film_v4)

            head = model.model[-1]
            self.assertIsInstance(head, ah.AttrDetect)
            if use_film:
                self.assertTrue(hasattr(head, "cv3_attr_stem"))
                self.assertTrue(hasattr(head, "gender_film"))
                self.assertTrue(hasattr(head, "age_film"))
            if film_v4:
                self.assertTrue(hasattr(head, "age_dw"))
                self.assertTrue(hasattr(head, "gender_dw"))
                self.assertTrue(hasattr(head, "scale_emb"))
                self.assertEqual(tuple(head.age_out_weight.shape), (3, 4, c_attr))
                self.assertEqual(tuple(head.gender_out_weight.shape), (3, 3, c_attr))
                # Subadult has 1 image vs adult 69 images -> age weight > 1.0 and capped <= 2.5
                self.assertAlmostEqual(info["age_dir_weights"][0], 1.0, places=4)
                self.assertGreater(info["age_dir_weights"][1], 1.5)
                self.assertLessEqual(info["age_dir_weights"][1], 2.5)

            # Eval forward: shape (B, 4+nc, N) and probabilities in [0, 1]
            model.eval()
            x = torch.randn(2, 3, 128, 128)
            with torch.no_grad():
                out = model(x)
            y = out[0] if isinstance(out, tuple) else out
            self.assertEqual(y.shape[0], 2)
            self.assertEqual(y.shape[1], 4 + 6)
            probs = y[:, 4:, :]
            self.assertGreaterEqual(float(probs.min()), 0.0)
            self.assertLessEqual(float(probs.max()), 1.0 + 1e-5)

            # Train forward + AttrDetectionLoss backward (verify ALL head params receive grads for DDP safety)
            from types import SimpleNamespace
            model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
            model.train()
            criterion = model.init_criterion()
            self.assertIsInstance(criterion, ah.AttrDetectionLoss)
            preds = model(x)
            if film_v4:
                # Sparse training mode: no dense (B, 3/4, N) tensors allocated in forward_head
                self.assertIn("h_age", preds)
                self.assertIn("h_gender", preds)
                self.assertNotIn("gender", preds)
            batch = {
                "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
                "cls": torch.tensor([[2.0], [4.0], [5.0]]),
                "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.25, 0.25, 0.2, 0.2], [0.6, 0.6, 0.25, 0.25]]),
            }
            loss, loss_items = criterion(preds, batch)
            if isinstance(loss_items, dict):
                self.assertEqual(len(loss_items), 4)
                self.assertTrue(any("attr" in k for k in loss_items))
            else:
                self.assertEqual(loss_items.numel(), 4)
            self.assertTrue(torch.isfinite(loss.sum()))
            loss.sum().backward()
            if use_film:
                self.assertIsNotNone(head.sp_emb_proj[0].weight.grad)
                self.assertIsNotNone(head.gender_film.weight.grad)
                self.assertIsNotNone(head.age_film.weight.grad)
            if film_v4:
                # Every single trainable parameter in AttrDetect must have a grad (find_unused_parameters=False safe)
                missing = [
                    n for n, p in head.named_parameters()
                    if p.requires_grad and p.grad is None
                ]
                self.assertEqual(missing, [], f"V4 parameters missing grad (DDP unsafe): {missing}")

                # Also test empty-target (all-background) batch DDP safety
                model.zero_grad()
                preds_bg = model(x)
                empty_batch = {
                    "batch_idx": torch.zeros((0,), dtype=torch.float32),
                    "cls": torch.zeros((0, 1), dtype=torch.float32),
                    "bboxes": torch.zeros((0, 4), dtype=torch.float32),
                }
                loss_bg, _ = criterion(preds_bg, empty_batch)
                self.assertTrue(torch.isfinite(loss_bg.sum()))
                loss_bg.sum().backward()
                missing_bg = [
                    n for n, p in head.named_parameters()
                    if p.requires_grad and p.grad is None
                ]
                self.assertEqual(missing_bg, [], f"V4 empty-batch parameters missing grad: {missing_bg}")

            # Optimizer & bias clamp
            if not free_bias:
                opt = ah.build_protected_adamw(model, lr=5e-4, cls_bias_eps=1e-2)
                self.assertEqual(len(opt.param_groups), 4)
                with torch.no_grad():
                    head.cv3[0][-1].bias.fill_(-20.0)
                ah.clamp_species_cls_bias(model)
                self.assertGreaterEqual(float(head.cv3[0][-1].bias.min()), ah.CLS_BIAS_FLOOR - 1e-6)

            # Checkpoint roundtrip
            model.eval()
            with torch.no_grad():
                y_pre = model(x)
                y_pre = y_pre[0] if isinstance(y_pre, tuple) else y_pre
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / f"model_film_{use_film}_v4_{film_v4}.pt"
                torch.save({"model": model}, ckpt)
                loaded = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
                loaded.eval()
                with torch.no_grad():
                    y2 = loaded(x)
                    y2 = y2[0] if isinstance(y2, tuple) else y2
                self.assertTrue(torch.allclose(y_pre, y2, atol=1e-5))

                # V5 warm-start & V5.1 regularization test (dropout + label smoothing preserve state_dict)
                if film_v4:
                    fresh = DetectionModel(cfg="yolo11n.yaml", nc=6, verbose=False)
                    fresh.load(loaded)  # loads backbone + neck, skips AttrDetect head
                    ws_info = ah.upgrade_model_to_attr_detect(
                        fresh, registry, {"0": 100, "1": 10, "2": 5, "3": 4, "4": 1, "5": 50},
                        total_train_images=170, seed=99,
                        use_film=True, film_v4=True, c_attr=c_attr, sp_emb_dim=64, free_bias=True,
                        age_balance_power=0.25, attr_dropout=0.1, attr_label_smoothing=0.05,
                        source_head=loaded.model[-1],
                    )
                    self.assertTrue(ws_info["warm_started"])
                    self.assertAlmostEqual(ws_info["attr_dropout"], 0.1)
                    self.assertAlmostEqual(ws_info["attr_label_smoothing"], 0.05)
                    fresh.eval()
                    with torch.no_grad():
                        y_ws = fresh(x)
                        y_ws = y_ws[0] if isinstance(y_ws, tuple) else y_ws
                    self.assertTrue(torch.allclose(y_pre, y_ws, atol=1e-5))
                    # Verify regularized loss & dropout run cleanly in train mode
                    fresh.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
                    fresh.train()
                    crit_reg = fresh.init_criterion()
                    self.assertAlmostEqual(crit_reg.attr_label_smoothing, 0.05)
                    loss_reg, _ = crit_reg(fresh(x), batch)
                    self.assertTrue(torch.isfinite(loss_reg.sum()))
                    loss_reg.sum().backward()


if __name__ == "__main__":
    unittest.main()
