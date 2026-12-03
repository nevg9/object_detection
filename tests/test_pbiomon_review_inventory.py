"""Verify review requests preserve source occurrences and immutable identities."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from pbiomon_sync import Store, digest, now, resource_key, save_page, sha256_file
from test_pbiomon_sync import page, record


class ReviewRequestTests(unittest.TestCase):
    def test_completed_media_are_indexed_without_guessing_box_associations(self):
        photo = record(rid="photo")
        attrs = photo["finalIdentification"]["attributes"]
        attrs[0].update(gender="无法区分", unsupported={"original": [None, "kept"]})
        attrs.append(attrs[0].copy())
        attrs[1]["age"] = None
        photo["finalIdentification"]["boxes"].append(photo["finalIdentification"]["boxes"][0].copy())
        for box in photo["finalIdentification"]["boxes"]:
            box["attributeIndex"] = 1
        photo["finalIdentification"]["boxCount"] = 2
        other = record(rid="photo", species="s2")
        other["finalIdentification"]["boxes"] = []
        other["finalIdentification"]["boxCount"] = 0
        del other["finalIdentification"]["attributes"]
        video = record(rid="video", kind="VIDEO")
        source_box = video["finalIdentification"]["boxes"][0]
        video["finalIdentification"]["boxes"].extend([
            {**source_box, "frameId": None, "tsMs": None},
            {**source_box, "tsMs": 41},
        ])
        video["finalIdentification"]["boxCount"] = 3

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "archive"
            store = Store(root)
            try:
                run, _ = store.create_or_resume_run("2026-11-02", "2026-11-01", {})
                task = store.next_task(run)
                response = page([photo, other, video, record(rid="not-downloaded")])
                source_page = save_page(root, task, response)
                store.ingest_page(task, response, source_page)
                for kind, name in (("PHOTO", "photo"), ("VIDEO", "video")):
                    key = resource_key(kind, name)
                    data = name.encode()
                    media = root / "raw" / "objects" / key
                    media.parent.mkdir(parents=True, exist_ok=True)
                    media.write_bytes(data)
                    row = store.db.execute(
                        "SELECT * FROM resources WHERE resource_key=?", (key,),
                    ).fetchone()
                    store.completed(row, {
                        "file_path": str(media.relative_to(root)), "sha256": sha256_file(media),
                        "byte_size": len(data), "content_type": "application/octet-stream",
                        "width": 100, "height": 80, "media": {}, "file_mtime_ns": media.stat().st_mtime_ns,
                        "completed_at": now(),
                    })
                store.export_annotations()
            finally:
                store.close()
            command = [
                sys.executable, "-B", str(TOOLS / "pbiomon_review_inventory.py"), "--archive", str(root),
            ]
            out = Path(temporary) / "requests"
            subprocess.run(command + ["--out", str(out), "--review-requests"],
                           check=True, capture_output=True, text=True)
            with gzip.open(out / "review-requests.jsonl.gz", "rt", encoding="utf-8") as stream:
                submitted = {row["approval_header"]["resource_id"]: row for row in map(json.loads, stream)}
            self.assertEqual(submitted.keys(), {"photo", "video"})
            for row in submitted.values():
                header = row["approval_header"]
                bundle = json.loads((root / row["bundle_path"]).read_bytes())
                self.assertEqual(header["bundle_sha256"], digest(bundle))
                self.assertEqual(header["media_sha256"], bundle["file"]["sha256"])
                self.assertNotIn("frames", row)
                self.assertNotIn("immutable_bundle_missing", row["pending"])
            photo_request = submitted["photo"]
            self.assertEqual(photo_request["source_annotations"][0]["attributes"], attrs)
            self.assertNotIn("attributes", photo_request["source_annotations"][1])
            self.assertEqual([b["attributeIndex"] for b in photo_request["source_annotations"][0]["boxes"]], [1, 1])
            self.assertNotIn("box_to_attribute_link_review", photo_request["pending"])
            self.assertNotIn("incomplete_age_or_gender", photo_request["pending"])
            self.assertIn("identification_items_missing", photo_request["pending"])
            self.assertEqual(photo_request["source_frames"][0]["source_box_refs"], [
                {"species_id": "s1", "box_index": 0}, {"species_id": "s1", "box_index": 1},
            ])
            video_request = submitted["video"]
            self.assertEqual(video_request["source_frames"], [{"frame_id": 1, "source_box_refs": [
                {"species_id": "s1", "box_index": 0, "source_ts_ms": 40},
                {"species_id": "s1", "box_index": 2, "source_ts_ms": 41},
            ]}])
            self.assertEqual(video_request["unlocated_source_boxes"], [{"species_id": "s1", "box_index": 1}])
            self.assertNotIn("conflicting_video_box_timestamps", video_request["pending"])
            self.assertIn("box_to_attribute_link_review", video_request["pending"])

            inventory = Path(temporary) / "inventory"
            subprocess.run(command + ["--out", str(inventory)], check=True, capture_output=True, text=True)
            report = json.loads((inventory / "receipt.json").read_bytes())
            self.assertEqual(report["status"], "indexed")
            self.assertEqual(set(report["files"]), {"photo-identities.jsonl.gz", "annotation-reviews.jsonl.gz"})
            self.assertEqual(report["counts"]["PHOTO:records"], 2)
            self.assertEqual(report["counts"]["VIDEO:records"], 1)
            self.assertNotIn("PHOTO:review:box_to_attribute_link_review", report["counts"])
            self.assertEqual(report["counts"]["VIDEO:review:box_to_attribute_link_review"], 1)
