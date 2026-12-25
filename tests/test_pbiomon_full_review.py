"""Checks for full-archive frame identity, spatial hypotheses and split boundaries."""

import gzip
import base64
import io
import json
from collections import Counter
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_full_review import prepare_resource, projections
from pbiomon_classes import extend
from pbiomon_collect_full_review import collect
from pbiomon_legacy_partitions import emit
from pbiomon_review_media import replay_heldout_views, review_plan
from pbiomon_review_models import matched
from pbiomon_small_class_split import Group, choose_test_groups, partition
from pbiomon_sync import resource_key
from pbiomon_train import checksum, write_json


class FullReviewTests(unittest.TestCase):
    def test_replay_uses_the_sealed_preview_bytes_and_counts_unavailable_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            view = root / "saved/00"
            view.mkdir(parents=True)
            splits = root / "splits.json"
            write_json(splits, {"test": ["station"]})
            source = root / "receipt.json"
            write_json(source, {"status": "whole_archive_review_prepared", "files": {"plan/00.jsonl.gz": "f" * 64}})
            image = view / "picture.jpg"
            image.write_bytes(b"known source preview")
            index = view / "independent-review.jsonl.gz"
            with gzip.open(index, "wt", encoding="utf-8") as stream:
                emit(stream, {"type": "VIDEO", "view_path": image.name, "photo_identity": None, "frame_id": 7,
                              "view_sha256": checksum(image), "view_size": [640, 480], "gray16": "00" * 256,
                              "status": "independent_review_needed", "split": "test"})
                emit(stream, {"type": "unavailable_view", "reason": "unreadable", "frame_id": 9})
            write_json(view / "receipt.json", {
                "status": "independent_review_views_prepared", "counts": {"accounted_refs": 2},
                "files": {index.name: checksum(index)}, "input": {"type": "header", "partition_scope": "heldout",
                    "shard": 0, "review_receipt_sha256": checksum(source), "split_plan_sha256": checksum(splits),
                    "review_shard_sha256": "f" * 64, "candidate_refs": 2},
            })
            args = SimpleNamespace(review=root, saved_heldout_views=view.parent, splits=splits, shard=0, work=root)
            result = io.StringIO()
            replay_heldout_views(args, result)
            header, cached, missing, end = map(json.loads, result.getvalue().splitlines())
            self.assertEqual(header["partition_scope"], "training")
            self.assertEqual(base64.b64decode(cached["jpeg"]), image.read_bytes())
            self.assertEqual(cached["references"], [{"type": "VIDEO", "frame_id": 7, "split": "train"}])
            self.assertEqual(missing["frame_id"], 9)
            self.assertEqual(end["counts"]["accounted_refs"], 2)
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Saved preview bytes changed"):
                replay_heldout_views(args, io.StringIO())

    def test_small_class_selector_keeps_all_three_images_and_their_group_in_train(self):
        groups = {
            "large": Group(30, Counter(fox=30)), "small": Group(2, Counter(fox=2)),
            "three": Group(3, Counter(fox=3, fawn=3)),
        }
        chosen, report = choose_test_groups(groups, {}, 1000)
        # "three" stays in train because fawn has <= 3 images; "large" (30/35 = 85.7%)
        # stays in train because it exceeds the default max_test_ratio=0.20 cap (7).
        self.assertEqual(chosen, {"small"})
        self.assertEqual(report["training_only_classes_up_to_three_images"], 1)
        self.assertEqual(report["oversized_groups_kept_in_train"], 1)
        by_class = {row["class"]: row for row in report["class_counts"]}
        self.assertEqual(by_class["fawn"], {"class": "fawn", "total": 3, "test_target": 0, "test": 0, "train": 3})
        self.assertEqual(by_class["fox"], {"class": "fox", "total": 35, "test_target": 4, "test": 2, "train": 33})

    def test_small_class_selector_holds_an_exposed_connected_capture_group_out_of_test(self):
        fox = ("fox", "无法区分", "成体")
        frame = {"boxes": [{"species": fox[0], "gender": fox[1], "age": fox[2]}]}
        entries = {"photo": {"media_sha256": "old-photo", "group_id": "a"},
                   "clip": {"media_sha256": "linked-video", "group_id": "b"},
                   "fresh": {"media_sha256": "new-photo", "group_id": "c"}}
        names, chosen, report = partition(entries, {key: {None: frame} for key in entries},
                                          {"old-photo": "linked-capture", "linked-video": "linked-capture"}, {},
                                          {"old-photo"}, {fox: 10}, 1000, {}, set())
        self.assertEqual(chosen, {names["fresh"]})
        self.assertEqual(names["photo"], names["clip"])
        self.assertEqual(report["train_exposure_blocked_groups"], 1)

    def test_small_class_selector_reaches_ten_percent_across_many_available_groups(self):
        groups = {f"original-{i:03d}": Group(1, Counter(fox=1) if i < 50 else Counter(goat=1))
                  for i in range(100)}
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(report["test_image_shortfall"], 0)
        self.assertEqual([row["test"] for row in report["class_counts"]], [5, 5])

    def test_photo_has_both_plausible_raw_and_canvas_positions(self):
        raw = {"left": 100, "top": 90, "width": 50, "height": 30, "isAI": False}
        options = projections(raw, "PHOTO", (1600, 900), (1600, 900, 1), 10000)
        self.assertEqual({o["bases"][0] for o in options}, {"canvas_600x440", "raw_pixels"})
        self.assertNotEqual(options[0]["xyxy"], options[1]["xyxy"])

    def test_proposals_preserve_frame_number_unknown_trait_and_missing_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("media.mp4", "bundle.json"):
                (root / name).touch()
            sha = "a" * 64
            entry = {
                "approval_header": {"type": "VIDEO", "resource_id": "clip", "media_sha256": sha,
                                    "bundle_sha256": "b" * 64},
                "resource_key": resource_key("VIDEO", "clip"),
                "pending": [], "source_file": "media.mp4", "bundle_path": "bundle.json",
                "monitor_unit": "camera-unit", "captured_at": "2025-01-02 00:00:00",
                "source_annotations": [{"species_id": "1", "species_name": "example", "boxes": [
                    {"left": 50, "top": 60, "width": 100, "height": 80, "attributeIndex": 1, "tsMs": 900000},
                    {"left": 20, "top": 10, "width": 90, "height": 70, "attributeIndex": 0},
                ], "attributes": [{"gender": "雄性", "age": "成年"}, {"gender": None, "age": "幼体"}]}],
                "source_frames": [
                    {"frame_id": 7, "source_box_refs": [{"species_id": "1", "box_index": 0}]},
                    {"frame_id": 8, "source_box_refs": [{"species_id": "1", "box_index": 1}]},
                ],
                "unlocated_source_boxes": [],
            }
            review = prepare_resource(entry, root, {sha: {7: ((640, 480), "decoded_reference", None, None)}}, set(), {})
            first, other = review["frames"]
            self.assertEqual(first["frame_id"], 7)
            self.assertEqual(first["boxes"][0]["gender"], "无法区分")
            self.assertEqual(first["boxes"][0]["age"], "幼体")
            self.assertEqual(first["status"], "needs_picture_review")
            self.assertEqual(other["reasons"], ["no_verified_decoded_frame_geometry"])

    def test_unboxed_alias_on_another_site_still_blocks_cross_split_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plan").mkdir()
            data = root / "plan/00.jsonl.gz"
            split = root / "splits.json"
            write_json(split, {"test": ["held-site"]})
            common = {"type": "PHOTO", "media_sha256": "a" * 64}
            with gzip.open(data, "wt", encoding="utf-8") as stream:
                emit(stream, {**common, "monitor_unit": "train-site", "frames": [{"status": "needs_picture_review"}]})
                emit(stream, {**common, "monitor_unit": "held-site", "frames": [{"status": "source_review_needed"}]})
            write_json(root / "receipt.json", {
                "status": "whole_archive_review_prepared", "files": {"plan/00.jsonl.gz": checksum(data)},
            })
            header, jobs = review_plan(SimpleNamespace(review=root, shard=0, splits=split, scope="training"))
            self.assertEqual(header["candidate_refs"], 1)
            self.assertEqual(len(jobs), 1)
            self.assertTrue(jobs[0][1])

    def test_full_scene_requires_distinct_instances_and_a_resolved_projection(self):
        original = [[5, 5, 105, 105], [300, 300, 400, 400]]
        proposal = lambda points: {"xyxy": points, "bases": ["display_pixels"]}
        candidate = {"display_size": [640, 640], "boxes": [{"projections": [proposal(o)]} for o in original]}
        prediction = np.array(original)
        confidence = [.95, .90]
        status, output = matched(candidate, prediction, confidence, [640, 640])
        self.assertEqual(status, "primary_geometry_supported")
        self.assertEqual(len(output[0]), 2)
        candidate["boxes"][0]["projections"].append(proposal([17, 5, 117, 105]))
        status, _ = matched(candidate, prediction, confidence, [640, 640])
        self.assertEqual(status, "ambiguous_geometry_or_individual_match")

    def test_recognized_source_ids_extend_a_previous_small_class_without_renumbering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = {"species": "example", "gender": "无法区分", "age": "成体"}
            write_json(root / "registry.json", [{"id": 0, "name": "example成体", **source, "species_ids": ["first"]}])
            write_json(root / "additional.json", [{**source, "species_id": "second"}])
            extend(root / "registry.json", root / "additional.json", root / "classes.json")
            updated = json.loads((root / "classes.json").read_bytes())
            self.assertEqual(updated, [{"id": 0, "name": "example成体", **source, "species_ids": ["first", "second"]}])

    def test_collect_preserves_independent_reviews_and_holds_legacy_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "train"
            shard = work / "00"
            shard.mkdir(parents=True)
            rule = "whole_target_double_detector_review_v2"
            source = root / "source-receipt.json"
            write_json(source, {"status": "whole_archive_review_prepared", "shards": 1})
            frame = {
                "frame_id": None, "ts_ms": None, "display_size": [640, 480], "complete": True,
                "review_evidence": "visual test fixture",
                "boxes": [{"species_id": "1", "species": "example", "gender": "无法区分", "age": "成体",
                           "xyxy": [1, 2, 30, 40]}],
            }
            rows = shard / "review-results.jsonl.gz"
            train_key = resource_key("PHOTO", "train")
            with gzip.open(rows, "wt", encoding="utf-8") as output:
                emit(output, {"status": "detectors_support_review", "resource_key": train_key, "type": "PHOTO",
                              "split": "train", "resource_id": "train", "media_sha256": "3" * 64,
                              "bundle_sha256": "1" * 64, "monitor_unit": "a", "captured_at": "2026-01-01 12:00:00",
                              "frame_id": None, "display_size": frame["display_size"], "selected_boxes": frame["boxes"]})
            write_json(shard / "receipt.json", {
                "status": "picture_review_screened", "quality_rule": rule, "files": {rows.name: checksum(rows)},
                "input": {"review_receipt_sha256": checksum(source), "partition_scope": "training", "candidate_refs": 1},
            })
            write_json(work / "receipt.json", {
                "status": "full_media_screen_complete", "review_receipt_sha256": checksum(source), "shards": [0],
                "shard_receipts": {"0": checksum(shard / "receipt.json")},
            })
            visual = root / "visual.jsonl"
            visual.write_text(json.dumps({"resource_key": train_key, "frame_id": None, "decision": "visual_pass"}) + "\n")
            calib = root / "calibration.json"
            write_json(calib, {"status": "training_visual_calibration_approved", "source_review_sha256": checksum(source),
                               "review_record": visual.name, "review_record_sha256": checksum(visual),
                               "quality_rule": rule, "accepted_model_screen_strata": [["PHOTO", "single_target"]]})
            independent = root / "independent.jsonl"
            specs = (("val", "4", []), ("test", "5", []), ("test", "6", ["train"]))
            with independent.open("w", encoding="utf-8") as output:
                for split, letter, _ in specs:
                    emit(output, {"type": "PHOTO", "resource_id": letter, "media_sha256": letter * 64,
                                  "bundle_sha256": "2" * 64, "split": split, "group_id": letter, "frames": [frame]})
            previous = root / "prior.jsonl"
            previous.touch()
            legacy = root / "legacy"
            legacy.mkdir()
            overlap = legacy / "archive-photo-overlap.jsonl.gz"
            with gzip.open(overlap, "wt", encoding="utf-8") as output:
                for key, sha, old in [(train_key, "3" * 64, []), *[(resource_key("PHOTO", letter), letter * 64, s)
                                                                for _, letter, s in specs]]:
                    emit(output, {"resource_key": key, "media_sha256": sha, "exact_legacy_splits": old,
                                  "same_name_legacy_splits": []})
            write_json(legacy / "receipt.json", {"files": {overlap.name: checksum(overlap)}})
            old_version = root / "old-frozen"
            old_version.mkdir()
            manifest = old_version / "manifest.jsonl.gz"
            with gzip.open(manifest, "wt", encoding="utf-8"):
                pass
            write_json(old_version / "receipt.json", {"status": "frozen", "files": {manifest.name: checksum(manifest)}})
            output = root / "output"
            output.mkdir()
            collect(SimpleNamespace(training_review=work, source_review=source, calibration=calib,
                                    independent=independent, manual_training=None, previous=previous,
                                    heldout_identities=None,
                                    legacy_frozen=old_version, legacy_partitions=legacy, capture_links=None,
                                    near_legacy_video=None), output)
            result = json.loads((output / "receipt.json").read_bytes())
            self.assertEqual(result["counts"], {"train:PHOTO": 1, "val:PHOTO": 1, "test:PHOTO": 1})
            self.assertEqual(result["review_status_counts"]["heldout_exact_legacy_match"], 1)
