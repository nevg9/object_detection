"""Unit tests for deterministic, detector-free v2 dataset planning."""

import gzip
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_classes import extend, load_registry
from pbiomon_deterministic_plan import (
    archive_camera_day_group,
    build_plan,
    frames_have_consistent_labels,
    has_mixed_space_duplicate_boxes,
    resolve_box_space,
    sample_video_frames_by_interval,
)
from pbiomon_freeze_dataset import BoxGeometryError
from pbiomon_legacy_partitions import emit
from pbiomon_sync import annotation_bundle, digest as bundle_digest, resource_key
from pbiomon_train import checksum, write_json


def _make_archive(root, resources_spec):
    """Create a minimal Pbiomon SQLite + bundle + media archive for testing."""
    (root / "state").mkdir(parents=True)
    db = sqlite3.connect(root / "state/state.sqlite")
    db.executescript("""
        CREATE TABLE runs (run_id TEXT, status TEXT, end_date TEXT, finished_at TEXT, started_at TEXT);
        CREATE TABLE resources (
            resource_type TEXT, resource_id TEXT, resource_key TEXT, metadata_json TEXT,
            status TEXT, file_path TEXT, sha256 TEXT, byte_size INTEGER,
            width INTEGER, height INTEGER, media_json TEXT,
            annotation_revision INTEGER, saved_revision INTEGER, annotation_dirty INTEGER
        );
        CREATE TABLE annotations (
            resource_type TEXT, resource_id TEXT, species_id TEXT, species_name TEXT,
            annotation_json TEXT, annotation_hash TEXT, first_seen_at TEXT,
            changed_at TEXT, source_page TEXT
        );
    """)
    db.execute("INSERT INTO runs VALUES ('run-1', 'complete', '2026-11-01', '2026-12-04T01:07:33+08:00', '2026-12-03T19:12:22+08:00')")

    for item in resources_spec:
        kind = item["type"]
        uid = item["resource_id"]
        key = resource_key(kind, uid)
        ext = "jpg" if kind == "PHOTO" else "mp4"
        media_rel = f"raw/objects/{key[:2]}/{key}.{ext}"
        media_path = root / media_rel
        media_path.parent.mkdir(parents=True, exist_ok=True)
        media_path.write_bytes(item.get("bytes", f"{kind}:{uid}".encode()))
        sha = item.get("sha256") or checksum(media_path)
        meta = {
            "resourceType": kind,
            "resourceId": uid,
            "fileName": item.get("fileName", f"{uid}.{ext}"),
            "monitorUnitId": item.get("monitorUnitId", "unit-1"),
            "capturedAt": item.get("capturedAt", "2025-10-01 08:00:00"),
        }
        w, h = item.get("size", (4000, 3000))
        media_json = json.dumps({"exif_orientation": item.get("orientation", 1)})
        res_row = {
            "resource_type": kind, "resource_id": uid, "resource_key": key,
            "metadata_json": json.dumps(meta, ensure_ascii=False),
            "status": "done", "file_path": media_rel, "sha256": sha,
            "byte_size": media_path.stat().st_size, "width": w, "height": h,
            "media_json": media_json, "annotation_revision": 1,
            "saved_revision": 1, "annotation_dirty": 0,
        }
        db.execute("""
            INSERT INTO resources VALUES (
                :resource_type, :resource_id, :resource_key, :metadata_json,
                :status, :file_path, :sha256, :byte_size, :width, :height,
                :media_json, :annotation_revision, :saved_revision, :annotation_dirty
            )
        """, res_row)
        anno_rows = []
        for anno in item["annotations"]:
            payload = {
                "speciesId": anno["species_id"],
                "speciesName": anno["species_name"],
                "finalIdentification": {
                    "id": anno.get("id", "fid-1"),
                    "boxes": anno["boxes"],
                    "attributes": anno.get("attributes", []),
                },
                "ai": {"hasResult": False, "species": []},
            }
            ahash = bundle_digest(payload)
            arow = {
                "resource_type": kind, "resource_id": uid,
                "species_id": anno["species_id"], "species_name": anno["species_name"],
                "annotation_json": json.dumps(payload, ensure_ascii=False),
                "annotation_hash": ahash, "first_seen_at": "2026-11-01T00:00:00+08:00",
                "changed_at": "2026-11-01T00:00:00+08:00", "source_page": "raw/pages/p1.json.gz",
            }
            db.execute("""
                INSERT INTO annotations VALUES (
                    :resource_type, :resource_id, :species_id, :species_name,
                    :annotation_json, :annotation_hash, :first_seen_at,
                    :changed_at, :source_page
                )
            """, arow)
            anno_rows.append(arow)

        bundle = annotation_bundle(res_row, anno_rows)
        bhash = bundle_digest(bundle)
        bpath = root / "raw/annotations" / kind / key[:2] / key / f"{bhash}.json"
        bpath.parent.mkdir(parents=True, exist_ok=True)
        write_json(bpath, bundle)

    db.commit()
    db.close()


class DeterministicPlanTests(unittest.TestCase):
    def test_resolve_box_space_covers_canvas_ai_65536_and_rejects_canvas_overshoot(self):
        # Non-AI box inside 600x440 on 4000x3000 -> canvas_600x440
        space, xyxy = resolve_box_space(
            {"left": 100, "top": 50, "width": 200, "height": 150, "isAI": None},
            "PHOTO", (4000, 3000), (4000, 3000, 1),
        )
        self.assertEqual(space, "canvas_600x440")
        self.assertGreater(xyxy[2], 1000)

        # Non-AI box slightly exceeding 600x440 (604) -> rejected as canvas_overshoot, NOT raw_pixels
        with self.assertRaises(BoxGeometryError) as ctx:
            resolve_box_space(
                {"left": 530, "top": 296, "width": 74, "height": 87, "isAI": None},
                "PHOTO", (8192, 4608), (8192, 4608, 1),
            )
        self.assertEqual(ctx.exception.reason, "canvas_overshoot")

        # AI box inside WxH -> raw_pixels
        space, xyxy = resolve_box_space(
            {"left": 1000, "top": 500, "width": 1200, "height": 900, "isAI": True},
            "PHOTO", (4000, 3000), (4000, 3000, 1),
        )
        self.assertEqual(space, "raw_pixels")
        self.assertEqual(xyxy, [1000, 500, 2200, 1400])

        # Non-AI box exceeding WxH up to 65536 -> raw_65536
        space, xyxy = resolve_box_space(
            {"left": 8000, "top": 12000, "width": 20000, "height": 18000, "isAI": None},
            "PHOTO", (4000, 3000), (4000, 3000, 1),
        )
        self.assertEqual(space, "raw_65536")
        self.assertAlmostEqual(xyxy[0], 8000 / 65536 * 4000, places=3)

        # Edge-touching box is ACCEPTED (no MIN_EDGE_MARGIN rejection!)
        space, xyxy = resolve_box_space(
            {"left": 0, "top": 0, "width": 1200, "height": 900, "isAI": True},
            "PHOTO", (4000, 3000), (4000, 3000, 1),
        )
        self.assertEqual(space, "raw_pixels")
        self.assertEqual(xyxy, [0, 0, 1200, 900])

    def test_mixed_space_duplicate_boxes_are_detected(self):
        # Same animal boxed twice: once in raw_65536 and once in canvas_600x440
        _, b65 = resolve_box_space(
            {"left": 14605, "top": 25964, "width": 11796, "height": 6367, "isAI": None},
            "PHOTO", (1280, 960), (1280, 960, 1),
        )
        _, bc = resolve_box_space(
            {"left": 133, "top": 162.078125, "width": 117, "height": 57, "isAI": None},
            "PHOTO", (1280, 960), (1280, 960, 1),
        )
        self.assertTrue(has_mixed_space_duplicate_boxes([
            {"coordinate_space": "raw_65536", "xyxy": b65},
            {"coordinate_space": "canvas_600x440", "xyxy": bc},
        ]))
        # Distinct boxes in mixed spaces are NOT flagged as duplicates
        _, bc_far = resolve_box_space(
            {"left": 450, "top": 20, "width": 100, "height": 80, "isAI": None},
            "PHOTO", (1280, 960), (1280, 960, 1),
        )
        self.assertFalse(has_mixed_space_duplicate_boxes([
            {"coordinate_space": "raw_65536", "xyxy": b65},
            {"coordinate_space": "canvas_600x440", "xyxy": bc_far},
        ]))

    def test_same_picture_consistent_label_dedup_vs_conflict(self):
        ref = {
            "display_size": [3264, 2448],
            "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体", "xyxy": [200, 700, 1400, 1600]}],
        }
        same_slightly_shifted = {
            "display_size": [3264, 2448],
            "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体", "xyxy": [210, 705, 1390, 1590]}],
        }
        different_species = {
            "display_size": [3264, 2448],
            "boxes": [{"species": "豹", "gender": "无法区分", "age": "成体", "xyxy": [200, 700, 1400, 1600]}],
        }
        non_overlapping = {
            "display_size": [3264, 2448],
            "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体", "xyxy": [2000, 100, 3000, 600]}],
        }
        self.assertTrue(frames_have_consistent_labels(ref, same_slightly_shifted))
        self.assertFalse(frames_have_consistent_labels(ref, different_species))
        self.assertFalse(frames_have_consistent_labels(ref, non_overlapping))

    def test_archive_camera_day_group_keeps_burst_shots_together(self):
        g1 = archive_camera_day_group("HLNP001A-CYG096-20231023-00797.JPG", "u1", "2023-12-12 09:04:33", "fallback1")
        g2 = archive_camera_day_group("HLNP001A-CYG096-20231023-00798.JPG", "u1", "2023-12-12 09:04:35", "fallback2")
        g3 = archive_camera_day_group("HLNP001A-CYG096-20231023-00900.JPG", "u1", "2023-12-13 09:04:35", "fallback3")
        self.assertEqual(g1, g2)
        self.assertNotEqual(g1, g3)

    def test_video_1fps_sampling_picks_one_frame_per_second_maximizing_class_coverage(self):
        frames = [
            {"frame_id": 0, "decoded_timestamp_ms": 0.0, "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体"}]},
            {"frame_id": 15, "decoded_timestamp_ms": 500.0, "boxes": [
                {"species": "虎", "gender": "无法区分", "age": "成体"},
                {"species": "虎", "gender": "雌性", "age": "成体"},
            ]},
            {"frame_id": 30, "decoded_timestamp_ms": 1000.0, "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体"}]},
            {"frame_id": 45, "decoded_timestamp_ms": 1500.0, "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体"}]},
            {"frame_id": 75, "decoded_timestamp_ms": 2500.0, "boxes": [{"species": "虎", "gender": "无法区分", "age": "成体"}]},
        ]
        kept, dropped = sample_video_frames_by_interval(frames, 1000)
        self.assertEqual([f["frame_id"] for f in kept], [15, 30, 75])
        self.assertEqual(dropped, 2)

    def test_exact_species_names_never_merge_leopard_or_asian_black_bear_and_dedups_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive = root / "archive"
            # Build archive with 豹, 亚洲黑熊, 虎, a legacy-filename duplicate, and a 1-FPS video
            _make_archive(archive, [
                {
                    "type": "PHOTO", "resource_id": "leopard-1", "fileName": "HLNP-001.jpg",
                    "annotations": [{
                        "species_id": "20240328_000014711", "species_name": "豹",
                        "boxes": [{"left": 100, "top": 80, "width": 200, "height": 150, "isAI": None, "attributeIndex": 0}],
                        "attributes": [{"gender": "难以鉴定", "age": "成体"}],
                    }],
                },
                {
                    "type": "PHOTO", "resource_id": "bear-1", "fileName": "NEW-BEAR-001.jpg",
                    "annotations": [{
                        "species_id": "20240328_000014469", "species_name": "亚洲黑熊",
                        "boxes": [{"left": 500, "top": 400, "width": 1000, "height": 900, "isAI": True, "attributeIndex": 0}],
                        "attributes": [{"gender": "雌性", "age": "幼体"}],
                    }],
                },
                {
                    "type": "PHOTO", "resource_id": "tiger-1", "fileName": "HLNP-TIGER-001.jpg",
                    "annotations": [{
                        "species_id": "20240328_000014679", "species_name": "虎",
                        "boxes": [{"left": 0, "top": 10, "width": 1500, "height": 1200, "isAI": True, "attributeIndex": 0}],
                        "attributes": [{"gender": "难以鉴定", "age": "成体"}],
                    }],
                },
                {
                    "type": "PHOTO", "resource_id": "dup-legacy-1", "fileName": "LEGACY-000.JPG",
                    "annotations": [{
                        "species_id": "20240328_000120547", "species_name": "金钱豹",
                        "boxes": [{"left": 500, "top": 400, "width": 1000, "height": 900, "isAI": True, "attributeIndex": 0}],
                        "attributes": [{"gender": "难以鉴定", "age": "成体"}],
                    }],
                },
                {
                    "type": "VIDEO", "resource_id": "clip-1", "fileName": "CLIP-001.mp4",
                    "size": (1920, 1080), "sha256": "c" * 64,
                    "annotations": [{
                        "species_id": "20240328_000014469", "species_name": "亚洲黑熊",
                        "boxes": [
                            {"left": 100, "top": 100, "width": 400, "height": 300, "frameId": 0, "tsMs": 0, "attributeIndex": 0},
                            {"left": 110, "top": 100, "width": 400, "height": 300, "frameId": 10, "tsMs": 333, "attributeIndex": 0},
                            {"left": 120, "top": 100, "width": 400, "height": 300, "frameId": 30, "tsMs": 1000, "attributeIndex": 0},
                        ],
                        "attributes": [{"gender": "难以鉴定", "age": "成体"}],
                    }],
                },
            ])

            # Legacy registry with 金钱豹成体 and 黑熊成体 (0, 1)
            legacy_reg = root / "legacy-classes.json"
            write_json(legacy_reg, [
                {"id": 0, "name": "金钱豹成体", "species": "金钱豹", "gender": "无法区分", "age": "成体"},
                {"id": 1, "name": "黑熊成体", "species": "黑熊", "gender": "无法区分", "age": "成体"},
            ])

            # Legacy partitions: 20 clean training candidates so 10% holdout works
            legacy_dir = root / "legacy-parts"
            legacy_dir.mkdir()
            lp_path = legacy_dir / "legacy-partitions.jsonl.gz"
            with gzip.open(lp_path, "wt", encoding="utf-8") as stream:
                for i in range(20):
                    sha = f"{i:064x}"
                    emit(stream, {
                        "decision": "training_candidate",
                        "sha256": sha,
                        "image": f"LEGACY-{i:03d}.jpg",
                        "historical_split": "train",
                        "camera_day_from_filename": [f"cam-{i}", "2024-01-01"],
                        "dimensions": [1920, 1080],
                        "orientation": 1,
                        "rows": [[0 if i < 10 else 1, 0.5, 0.5, 0.3, 0.3]],
                    })
            write_json(legacy_dir / "receipt.json", {
                "status": "candidate_partitions",
                "files": {lp_path.name: checksum(lp_path)},
            })
            legacy_test = root / "legacy-test.jsonl"
            legacy_test.write_text("", encoding="utf-8")

            # Decoded video frame evidence for clip-1
            decoded_dir = root / "decoded"
            decoded_dir.mkdir()
            dec_path = decoded_dir / "decoded-frame-review-evidence.jsonl.gz"
            with gzip.open(dec_path, "wt", encoding="utf-8") as stream:
                emit(stream, {
                    "approval_header": {"media_sha256": "c" * 64},
                    "coded_stream_geometry": [{"rotation": 0}],
                    "frames": [
                        [0, [0], 0, 0, 1920, 1080],
                        [10, [333], 333300, 333300, 1920, 1080],
                        [30, [1000], 1000000, 1000000, 1920, 1080],
                    ],
                })
            write_json(decoded_dir / "receipt.json", {
                "status": "annotation_reference_review_index_checked",
                "files": {dec_path.name: checksum(dec_path)},
            })

            out = root / "plan"
            out.mkdir()
            args = SimpleNamespace(
                archive=archive, legacy_registry=legacy_reg, legacy_partitions=legacy_dir,
                legacy_test=legacy_test, decoded=decoded_dir, prefix=[], segment=[],
                capture_links=None, photo_identity=None, video_interval_ms=1000,
                keep_legacy_filename_overlap=False, out=out,
            )
            receipt = build_plan(args, out)
            self.assertFalse(receipt["species_aliases_enabled"])
            self.assertFalse(receipt["detector_screening_enabled"])
            self.assertEqual(receipt["archive_dedup_counts"]["PHOTO:dedup_legacy_filename_overlap"], 1)
            self.assertEqual(receipt["archive_scan_counts"]["VIDEO:valid_frames_before_1fps"], 3)
            self.assertEqual(receipt["archive_scan_counts"]["VIDEO:valid_frames_after_1fps"], 2)

            # Extend registry and verify 豹 and 亚洲黑熊 are separate from 金钱豹 and 黑熊
            extended = root / "classes.json"
            extend(legacy_reg, out / "approved-classes.json", extended)
            entries, _, by_name = load_registry(extended)
            self.assertIn("豹成体", by_name)
            self.assertIn("亚洲黑熊成体", by_name)
            self.assertIn("亚洲黑熊雌性幼体", by_name)
            self.assertIn("虎成体", by_name)
            self.assertNotEqual(by_name["豹成体"], by_name["金钱豹成体"])
            self.assertNotEqual(by_name["亚洲黑熊成体"], by_name["黑熊成体"])
            self.assertEqual(len(entries), 6)


if __name__ == "__main__":
    unittest.main()
