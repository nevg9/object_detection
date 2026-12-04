"""Checks for full-archive frame identity, spatial hypotheses and split boundaries."""

import gzip
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_full_review import prepare_resource, projections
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
