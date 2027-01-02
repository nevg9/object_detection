"""Unit tests for Species 2000 canonical taxonomy, dataset repacking, and Strategy-A mapped head transfer."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_legacy_partitions import emit
from pbiomon_repack_canonical_dataset import plan_split, repack_dataset
from pbiomon_species_canonical import (
    DEFAULT_CANONICAL_CONFIG,
    build_canonical_registry,
    load_canonical_rules,
)
from pbiomon_train import checksum, verify_dataset, write_json


class CanonicalSpeciesRulesTests(unittest.TestCase):
    def setUp(self):
        self.rules = load_canonical_rules(DEFAULT_CANONICAL_CONFIG)

    def test_all_confirmed_merges_and_preserved_species(self):
        merges = {
            "东北梅花鹿": "梅花鹿",
            "四川梅花鹿": "梅花鹿",
            "台湾梅花鹿": "梅花鹿",
            "华南梅花鹿": "梅花鹿",
            "鬣羚": "中华鬣羚",
            "豪猪": "马来豪猪",
            "牦牛": "家牦牛",
            "狗獾": "亚洲狗獾",
            "黑熊": "亚洲黑熊",
            "金钱豹": "豹",
            "高原兔": "灰尾兔",
            "隐纹花松鼠": "隐纹花鼠",
            "果子狸": "花面狸",
            "白腹巨鼠": "小泡巨鼠",
            "马来水鹿": "水鹿",
            "丛林鼠": "丛林小鼠",
            "人": "人类",
        }
        for raw, expected in merges.items():
            resolved, _ = self.rules.resolve_species(raw)
            self.assertEqual(resolved, expected, f"{raw} should map to {expected}")

        preserved = ("喜马拉雅鬣羚", "野牦牛", "帚尾豪猪", "松雀鹰", "日本松雀鹰", "鼬獾", "缅甸鼬獾", "虎")
        for sp in preserved:
            resolved, reason = self.rules.resolve_species(sp)
            self.assertEqual(resolved, sp)
            self.assertEqual(reason, "exact")

    def test_excluded_non_target_species_are_dropped(self):
        for bad in ("牦牛山山茶", "小茄", "红楠", "狍长喙蚤", "中华白蛉"):
            resolved, reason = self.rules.resolve_species(bad)
            self.assertIsNone(resolved)
            self.assertEqual(reason, "excluded_non_target_species")

    def test_human_collapses_gender_and_age(self):
        for raw, g, a in (("人", "无法区分", "成体"), ("人", "雄性", "成体"), ("人类", None, None)):
            tup, _ = self.rules.resolve_class_tuple(raw, g, a)
            self.assertEqual(tup, ("人类", None, None))

    def test_takin_location_split_and_unknown_prefix_error(self):
        expected = {
            "/mnt/data2/all_species/SNNR004X-BG0008-20211114-00503.jpg": ("秦岭羚牛", "中华扭角羚"),
            "SNNR005X-000063-20140826-00189.jpg": ("秦岭羚牛", "中华扭角羚"),
            "SCNR015X-X00045-20170428-01467.jpg": ("四川羚牛", "中华扭角羚"),
            "SCNR001X-HX0103-20220213-5106.JPG": ("四川羚牛", "中华扭角羚"),
            "GSNR022X-000053-20180608-00056.jpg": ("四川羚牛", "中华扭角羚"),
        }
        for path, (exp_sp, exp_parent) in expected.items():
            sp, _ = self.rules.resolve_species("羚牛(扭角羚)", source_name=path)
            self.assertEqual(sp, exp_sp)
            self.assertEqual(self.rules.parent_for(sp), exp_parent)
        self.assertEqual(self.rules.parent_for("不丹羚牛"), "喜马拉雅扭角羚")
        with self.assertRaises(ValueError):
            self.rules.resolve_species("羚牛(扭角羚)", source_name="XZNR999X-001.jpg")

    def test_compact_registry_inherits_highest_priority_legacy_id(self):
        legacy = [
            {"id": 0, "name": "人类", "species": "人类", "gender": None, "age": None},
            {"id": 1, "name": "人成体", "species": "人", "gender": "无法区分", "age": "成体"},
            {"id": 2, "name": "豪猪成体", "species": "豪猪", "gender": "无法区分", "age": "成体"},
            {"id": 3, "name": "马来豪猪成体", "species": "马来豪猪", "gender": "无法区分", "age": "成体"},
            {"id": 4, "name": "黑熊成体", "species": "黑熊", "gender": "无法区分", "age": "成体"},
            {"id": 5, "name": "白腹巨鼠成体", "species": "白腹巨鼠", "gender": "无法区分", "age": "成体"},
        ]
        observed = {
            ("人类", None, None),
            ("马来豪猪", "无法区分", "成体"),
            ("亚洲黑熊", "无法区分", "成体"),
            ("小泡巨鼠", "无法区分", "成体"),
            ("虎", "无法区分", "成体"),
        }
        entries, by_key = build_canonical_registry(
            observed, legacy, self.rules, legacy_class_image_counts={0: 0, 1: 4, 2: 7723, 3: 34, 4: 1986, 5: 26459}
        )
        self.assertEqual([r["id"] for r in entries], list(range(5)))
        by_name = {r["name"]: r for r in entries}
        # 马来豪猪成体 must inherit legacy 豪猪成体 (id=2, 7723 imgs), NOT old 马来豪猪成体 (id=3, 34 imgs).
        self.assertEqual(by_name["马来豪猪成体"]["source_legacy_id"], 2)
        self.assertEqual(by_name["马来豪猪成体"]["merged_legacy_ids"], [2, 3])
        self.assertEqual(by_name["亚洲黑熊成体"]["source_legacy_id"], 4)
        self.assertEqual(by_name["小泡巨鼠成体"]["source_legacy_id"], 5)
        self.assertEqual(by_name["人类"]["source_legacy_id"], 1)
        self.assertIsNone(by_name["虎成体"]["source_legacy_id"])
        self.assertIn(("虎", "无法区分", "成体"), by_key)

    def test_repack_canonical_dataset_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            src = root / "source-frozen"
            for split in ("train", "test"):
                (src / "images" / split).mkdir(parents=True)
                (src / "labels" / split).mkdir(parents=True)

            # Miniature source classes: 0=人类, 1=黑熊成体, 2=羚牛(扭角羚)成体, 3=秦岭羚牛成体, 4=亚洲黑熊成体, 5=小茄雌性成体
            legacy_reg = [
                {"id": 0, "name": "人类", "species": "人类", "gender": None, "age": None},
                {"id": 1, "name": "黑熊成体", "species": "黑熊", "gender": "无法区分", "age": "成体"},
                {"id": 2, "name": "羚牛(扭角羚)成体", "species": "羚牛(扭角羚)", "gender": "无法区分", "age": "成体"},
                {"id": 3, "name": "秦岭羚牛成体", "species": "秦岭羚牛", "gender": "无法区分", "age": "成体"},
            ]
            src_classes = legacy_reg + [
                {"id": 4, "name": "亚洲黑熊成体", "species": "亚洲黑熊", "gender": "无法区分", "age": "成体", "species_ids": ["sp-bear"]},
                {"id": 5, "name": "小茄雌性成体", "species": "小茄", "gender": "雌性", "age": "成体", "species_ids": ["sp-plant"]},
            ]
            legacy_reg_path = root / "legacy-classes.json"
            write_json(legacy_reg_path, legacy_reg)
            write_json(src / "classes.json", src_classes)

            manifest_path = src / "manifest.jsonl.gz"
            with gzip.open(manifest_path, "wt", encoding="utf-8") as mf:
                # 12 legacy 黑熊成体 (1 per group) + 1 oversized group of 8 秦岭羚牛 + 2 small 羚牛(扭角羚) in SNNR004X + 1 background
                idx = 0
                def add_sample(origin, split, key, suffix, group_id, src_media, label_lines):
                    nonlocal idx
                    idx += 1
                    img_p = src / "images" / split / (key + suffix)
                    lbl_p = src / "labels" / split / (key + ".txt")
                    img_p.write_bytes(f"img-{key}".encode())
                    lbl_txt = "".join(f"{c} 0.5 0.5 0.2 0.2\n" for c in label_lines)
                    lbl_p.write_text(lbl_txt, encoding="ascii")
                    emit(mf, {
                        "key": key, "split": split, "origin": origin,
                        "group_id": group_id, "source_media": src_media,
                        "original_sha256": f"{idx:064x}",
                        "image": f"./images/{split}/{key}{suffix}",
                        "image_sha256": checksum(img_p),
                        "label": f"labels/{split}/{key}.txt",
                        "label_sha256": checksum(lbl_p),
                        "class_ids": sorted(set(label_lines)),
                    })

                for i in range(12):
                    add_sample("legacy", "train", f"leg_bear_{i}", ".jpg", f'["cam_b_{i}","2023-01-01"]', f"/old/CAMB-{i}.jpg", [1])
                # Oversized group of 8 秦岭羚牛 (was wrongly in test in old split!) + 2 small SNNR004X 羚牛(扭角羚)
                for i in range(8):
                    add_sample("legacy", "test", f"leg_takin_big_{i}", ".jpg", '["snnr004x-big","2023-02-01"]', f"/old/SNNR004X-BIG-{i}.jpg", [3])
                for i in range(2):
                    add_sample("legacy", "train", f"leg_takin_s_{i}", ".jpg", f'["snnr004x-s{i}","2023-02-02"]', f"/old/SNNR004X-S-{i}.jpg", [2])
                # 1 verified empty background
                add_sample("legacy", "train", "leg_bg_0", ".jpg", '["cam_bg","2023-03-01"]', "/old/BG-0.jpg", [])
                # 10 archive_photo 亚洲黑熊成体 + 1 excluded 小茄
                for i in range(10):
                    add_sample("archive_photo", "train", f"arch_bear_{i}", ".webp", f'["archive","g_{i}"]', f"raw/a_{i}.jpg", [4])
                add_sample("archive_photo", "train", "arch_plant_0", ".webp", '["archive","g_plant"]', "raw/plant.jpg", [5])

            write_json(src / "receipt.json", {
                "purpose": "comparison",
                "status": "frozen",
                "files": {
                    "manifest.jsonl.gz": checksum(manifest_path),
                    "classes.json": checksum(src / "classes.json"),
                },
            })

            out = root / "repacked"
            out.mkdir()
            args = SimpleNamespace(
                source_frozen=src,
                legacy_registry=legacy_reg_path,
                canonical_config=DEFAULT_CANONICAL_CONFIG,
                legacy_regression=None,
                max_test_ratio=0.20,
                out=out,
            )
            receipt = repack_dataset(args, out)
            # Plant sample excluded -> 33 kept samples (12+8+2+1 legacy + 10 archive)
            self.assertEqual(receipt["excluded_samples"], 1)
            self.assertEqual(sum(receipt["split_sizes"].values()), 33)
            # Only 2 canonical classes remain: 亚洲黑熊成体 (merged 黑熊+亚洲黑熊) & 秦岭羚牛成体 (merged 秦岭羚牛+SNNR 羚牛)
            canon_classes = json.loads((out / "classes.json").read_bytes())
            self.assertEqual([c["name"] for c in canon_classes], ["亚洲黑熊成体", "秦岭羚牛成体"])
            self.assertEqual(canon_classes[0]["source_legacy_id"], 1)
            self.assertEqual(canon_classes[1]["source_legacy_id"], 3)
            self.assertEqual(canon_classes[1]["taxonomy_parent"], "中华扭角羚")
            # Anti-inversion: the 8-image 秦岭羚牛 group must now be in train, NOT test!
            self.assertEqual(receipt["split_report"]["inverted_classes_test_gt_train"], 0)
            cc = json.loads((out / "class-counts.json").read_bytes())
            takin_id = str(canon_classes[1]["id"])
            self.assertGreaterEqual(cc["train"]["images"][takin_id], 8)
            self.assertLessEqual(cc["test"]["images"].get(takin_id, 0), 2)
            # Verify pbiomon_train.verify_dataset accepts the repacked frozen dataset!
            data_yaml, split_sizes = verify_dataset(
                {"receipt": str(out / "receipt.json"), "sha256": checksum(out / "receipt.json")},
                "comparison",
            )
            self.assertTrue(data_yaml.is_file())
            self.assertEqual(split_sizes, receipt["split_sizes"])
            # A dry run on the output must agree with the materialized split,
            # leave the freeze untouched and refuse subsequent label tampering.
            plan_dir = root / "candidate"
            plan_dir.mkdir()
            args.source_frozen = out
            plan = plan_split(args, plan_dir)
            self.assertEqual(plan["status"], "plan_only")
            self.assertEqual(plan["image_transitions"], {"train_to_train": 30, "test_to_test": 3})
            self.assertEqual(plan["files"]["candidate-counts.json"],
                             receipt["files"]["metadata/source-split-summary.json"])
            self.assertFalse((plan_dir / "train.txt").exists())
            alternatives = root / "alternatives"
            alternatives.mkdir()
            args.stage2_plans = True
            plans = plan_split(args, alternatives)
            self.assertEqual(plans["status"], "plan_only")
            self.assertEqual(plans["inner"]["image_transitions"]["test_to_test"], 3)
            self.assertEqual(plans["transfer"]["image_transitions"]["train_to_train"], 30)
            self.assertEqual(sum(plans["inner"]["boxes"].values()), 32)
            self.assertFalse((alternatives / "train.txt").exists())
            self.assertEqual(json.loads((alternatives / "plan.json").read_bytes()), plans)
            self.assertEqual(receipt["files"]["manifest.jsonl.gz"], checksum(out / "manifest.jsonl.gz"))
            label = next((out / "labels/train").glob("*.txt"))
            label.chmod(0o600)
            label.write_text("0 0.1 0.1 0.1 0.1\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                plan_split(args, plan_dir)

    def test_preserve_legacy_head_with_explicit_mapping(self):
        try:
            import torch
            from ultralytics.nn.modules.head import Detect
            from pbiomon_train import preserve_legacy_head
        except ImportError:
            self.skipTest("torch/ultralytics unavailable in local python")

        class DummyModel:
            def __init__(self, nc):
                self.model = [Detect(nc=nc, ch=(16, 32, 64))]

        old_m = DummyModel(4)
        new_m = DummyModel(5)
        # Give each old class distinct deterministic weights/biases
        with torch.no_grad():
            for lvl, branch in enumerate(old_m.model[-1].cv3):
                for c in range(4):
                    branch[-1].weight[c].fill_(float(lvl * 10 + c + 1))
                    branch[-1].bias[c].fill_(-12.0 - 0.1 * c)

        mapping = {0: 2, 1: 0, 2: 3}  # compact remapped classes; 3 & 4 are brand-new
        levels = preserve_legacy_head(new_m, old_m, 4, 5, seed=7, target_to_legacy=mapping)
        self.assertEqual(levels, 3)
        for old_b, new_b in zip(old_m.model[-1].cv3, new_m.model[-1].cv3):
            for dst, src in mapping.items():
                self.assertTrue(torch.equal(new_b[-1].weight[dst], old_b[-1].weight[src]))
                self.assertTrue(torch.equal(new_b[-1].bias[dst], old_b[-1].bias[src]))
            # Brand-new classes 3 & 4 should be calmly initialized near legacy bias mean (~-12.15)
            for added in (3, 4):
                self.assertAlmostEqual(float(new_b[-1].bias[added]), -12.15, places=3)


if __name__ == "__main__":
    unittest.main()
