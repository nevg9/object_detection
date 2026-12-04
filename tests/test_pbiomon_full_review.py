"""Checks for full-archive frame identity, spatial hypotheses and split boundaries."""

import gzip
import json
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
from pbiomon_review_media import review_plan
from pbiomon_review_models import matched
from pbiomon_sync import resource_key
from pbiomon_train import checksum, write_json


class FullReviewTests(unittest.TestCase):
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
