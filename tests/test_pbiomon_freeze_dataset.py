"""Check image identity, reviewed video frames, and capture groups during export."""

from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_classes import extend, load_registry
from pbiomon_freeze_dataset import (
    VIDEO_TIMING_REPORTS, BoxGeometryError, add_samples, approved_archive, box_pixels, capture_link_groups,
    check_training_box, copy_verified_video_frames, freeze, legacy_samples, photo_identity_groups, reviewed_boxes,
    staged_video_index, staged_video_inputs, validate_capture_splits, verified_prefix_index, verified_prefix_inputs, verified_segment_index,
    verified_segment_inputs, verified_video_timing, video_frames,
)
from pbiomon_sync import digest, resource_key
from pbiomon_train import checksum, verify_dataset


class CaptureLinkTests(unittest.TestCase):
    def review(self, kind, label, sha, split):
        return {"type": kind, "resource_id": label, "media_sha256": sha * 64, "split": split}

    def link(self, photo, video, status="same_capture_event"):
        return {
            "photo_key": resource_key("PHOTO", photo["resource_id"]), "photo_sha256": photo["media_sha256"],
            "video_key": resource_key("VIDEO", video["resource_id"]), "video_sha256": video["media_sha256"],
            "review": status, "review_evidence": "Confirmed capture fixture",
        }

    def groups(self, *links):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviewed-captures.jsonl"
            path.write_text("".join(json.dumps(link) + "\n" for link in links))
            return capture_link_groups(path)

    def test_reviewed_links_prevent_cross_split_via_a_duplicate_clip(self):
        first = self.review("PHOTO", "first", "a", "train")
        second = self.review("PHOTO", "second", "b", "test")
        middle = self.review("VIDEO", "original-video", "c", "train")
        alias = self.review("VIDEO", "duplicate-video", "c", "train")
        unreviewed = self.review("PHOTO", "unreviewed", "d", "test")
        expected, groups = self.groups(self.link(first, middle), self.link(second, alias),
                                       self.link(unreviewed, middle, "different_camera_view"))

        # The clip need not be selected for the two reviewed photos to share a split.
        with self.assertRaisesRegex(ValueError, "capture group crosses"):
            validate_capture_splits([first, second], expected, groups)
        splits = validate_capture_splits([first, {**second, "split": "train"}, unreviewed], expected, groups)
        self.assertEqual(splits, {("capture_link", groups[first["media_sha256"]]): "train"})
        self.assertNotIn(unreviewed["media_sha256"], groups)

    def test_changed_media_cannot_reuse_a_reviewed_link(self):
        photo = self.review("PHOTO", "photo", "a", "train")
        video = self.review("VIDEO", "video", "b", "train")
        expected, groups = self.groups(self.link(photo, video))
        with self.assertRaisesRegex(ValueError, "differs from its reviewed capture link"):
            validate_capture_splits([{**photo, "media_sha256": "c" * 64}], expected, groups)

    def test_copy_of_linked_photo_in_legacy_must_share_the_clip_split(self):
        photo = self.review("PHOTO", "photo", "a", "train")
        video = self.review("VIDEO", "video", "b", "test")
        expected, groups = self.groups(self.link(photo, video))
        splits = validate_capture_splits([video], expected, groups)
        legacy = ("legacy", "train", "legacy", Path("unused.jpg"), [],
                  {"original_sha256": photo["media_sha256"], "group_id": "legacy-99"})
        with self.assertRaisesRegex(ValueError, "capture group crosses"):
            add_samples([legacy], Path("."), None, None, {}, splits, {}, {}, 1, capture_groups=groups)


def split_metadata(root, archive_splits, legacy_splits):
    accepted = root / "archive.jsonl"
    accepted.write_text("".join(json.dumps({
        "type": "PHOTO", "resource_id": "archive-" + split, "media_sha256": "a" * 64, "split": split,
    }) + "\n" for split in archive_splits))
    legacy = root / "legacy.jsonl"
    legacy.write_text("".join(json.dumps({
        "sha256": str(i) * 64, "split": split, "exposure_evidence": "Reviewed historical split",
    }) + "\n" for i, split in enumerate(legacy_splits)))
    registry = root / "classes.json"
    registry.write_text(json.dumps([{"id": 0, "name": "Species", "species": "Species",
                                     "gender": "无法区分", "age": "无法区分"}]))
    (root / "receipt.json").write_text(json.dumps({
        "status": "candidate_partitions",
        "files": {
            "legacy-partitions.jsonl.gz": "a" * 64,
            "archive-photo-overlap.jsonl.gz": "b" * 64,
        },
    }))
    return SimpleNamespace(accepted=accepted, legacy_test=legacy, classes=registry, legacy_partitions=root)


class DeclaredSplitTests(unittest.TestCase):
    def test_train_only_archive_is_rejected_before_legacy_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = split_metadata(root, ["train"], ["test"])
            stage = root / "stage"
            stage.mkdir()
            with self.assertRaisesRegex(ValueError, "independent archive test, validation"):
                freeze(args, stage)
            self.assertEqual(list(stage.iterdir()), [])

    def test_validation_can_be_declared_by_historical_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = split_metadata(root, ["train", "test"], ["val", "test"])
            # Reaching the missing legacy payload verifies that declared roles passed preflight.
            with self.assertRaisesRegex(ValueError, "missing file: .*legacy-partitions"):
                freeze(args, root / "stage")

    def test_two_split_freeze_uses_one_test_list_and_checks_rare_classes_after_deduplication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = split_metadata(root, ["train", "test"], ["test"])
            args.small_class_train_test = True
            args.legacy_media_cache = None
            receipt_path = root / "receipt.json"
            receipt = json.loads(receipt_path.read_bytes())
            for name in receipt["files"]:
                with gzip.open(root / name, "wt"):
                    pass
                receipt["files"][name] = checksum(root / name)
            receipt_path.write_text(json.dumps(receipt))
            samples = []
            for i, (split, origin) in enumerate((("train", "legacy"), ("train", "archive_photo"),
                                                 ("train", "archive_photo"), ("test", "archive_photo"))):
                image = root / f"{i}.jpg"
                Image.new("RGB", (48, 48), (i * 40, 0, 0)).save(image)
                samples.append((str(i), split, origin, image, [(0, .5, .5, .4, .4)],
                                {"original_sha256": checksum(image), "group_id": str(i)}))
            stage = root / "stage"
            stage.mkdir()
            with (mock.patch("pbiomon_freeze_dataset.legacy_samples", return_value=samples[:1]),
                  mock.patch("pbiomon_freeze_dataset.approved_archive", return_value=samples[1:])):
                freeze(args, stage)
            seal = stage / "receipt.json"
            data, counts = verify_dataset({"receipt": str(seal), "sha256": checksum(seal)}, "comparison")
            self.assertEqual(counts, {"train": 3, "test": 1})
            config = json.loads(data.read_bytes())
            self.assertEqual(config["val"], config["test"])
            self.assertFalse((stage / "val.txt").exists())
            retry = root / "rare"
            retry.mkdir()
            with (mock.patch("pbiomon_freeze_dataset.legacy_samples", return_value=samples[:1]),
                  mock.patch("pbiomon_freeze_dataset.approved_archive", return_value=[samples[1], samples[3]])):
                with self.assertRaisesRegex(ValueError, "three or fewer distinct images"):
                    freeze(args, retry)


class PhotoIdentityTests(unittest.TestCase):
    def photo(self, name, sha, split):
        return {"type": "PHOTO", "resource_id": name, "media_sha256": sha, "split": split}

    def audit(self, folder, *photos):
        folder.mkdir()
        manifest = folder / "photo-display-identity-groups.jsonl.gz"
        with gzip.open(manifest, "wt") as stream:
            stream.write(json.dumps({
                "displayed_rgb_sha256": "e" * 64,
                "same_split_required": True,
                "members": [{**p, "resource_key": resource_key("PHOTO", p["resource_id"])} for p in photos],
            }) + "\n")
        receipt = folder / "receipt.json"
        receipt.write_text(json.dumps({
            "status": "display_identity_groups_and_raw_labels_audited",
            "files": {manifest.name: checksum(manifest)},
        }))
        return receipt, manifest

    def test_equal_photos_bridge_capture_links_via_an_unselected_member(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = self.photo("first", "a" * 64, "test")
            right = self.photo("alias", "b" * 64, "train")
            video = {"type": "VIDEO", "resource_id": "clip", "media_sha256": "c" * 64, "split": "train"}
            expected, displays = photo_identity_groups(*self.audit(root / "identity", left, right))
            links = root / "links.jsonl"
            links.write_text(json.dumps({
                "review": "same_capture_event", "review_evidence": "Confirmed same event",
                "photo_key": resource_key("PHOTO", right["resource_id"]), "photo_sha256": right["media_sha256"],
                "video_key": resource_key("VIDEO", video["resource_id"]), "video_sha256": video["media_sha256"],
            }) + "\n")
            expected, groups = capture_link_groups(links, photo_members=expected, display_groups=displays)
            self.assertEqual(groups[left["media_sha256"]], groups[video["media_sha256"]])
            with self.assertRaisesRegex(ValueError, "capture group crosses"):
                validate_capture_splits([left, video], expected, groups)

    def test_historical_exposure_of_an_unselected_equal_photo_blocks_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = split_metadata(root, ["train", "val", "test"], ["test"])
            photos = [self.photo("archive-" + split, sha * 64, split)
                      for split, sha in (("train", "a"), ("val", "b"), ("test", "c"))]
            args.accepted.write_text("".join(json.dumps(p) + "\n" for p in photos))
            old_photo = self.photo("historically-exposed", "d" * 64, "train")
            args.photo_identity = root / "identity"
            self.audit(args.photo_identity, photos[-1], old_photo)
            legacy, overlaps = (root / name for name in ("legacy-partitions.jsonl.gz", "archive-photo-overlap.jsonl.gz"))
            with gzip.open(legacy, "wt"):
                pass
            with gzip.open(overlaps, "wt") as stream:
                stream.write(json.dumps({
                    "resource_key": resource_key("PHOTO", old_photo["resource_id"]),
                    "media_sha256": old_photo["media_sha256"], "exact_legacy_splits": ["train"],
                }) + "\n")
            (root / "receipt.json").write_text(json.dumps({
                "status": "candidate_partitions", "files": {f.name: checksum(f) for f in (legacy, overlaps)},
            }))
            with self.assertRaisesRegex(ValueError, "capture group overlaps with historical training"):
                freeze(args, root / "stage")
            self.assertFalse((root / "stage").exists())

    def test_same_displayed_photo_requires_equal_reviewed_labels(self):
        for conflicting in (False, True):
            with self.subTest(conflicting=conflicting), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "images/train").mkdir(parents=True)
                (root / "labels/train").mkdir(parents=True)
                first, second = root / "first.jpg", root / "second.jpg"
                first.write_bytes(b"original A")
                second.write_bytes(b"original B")
                display = "a" * 64
                displays = {checksum(p): display for p in (first, second)}
                samples = [
                    (name, "train", origin, path, [(0, center, 0.5, 0.25, 0.25)], {
                        "original_sha256": checksum(path), "group_id": name,
                    })
                    for name, origin, path, center in (
                        ("legacy", "legacy", first, 0.5),
                        ("archive", "archive_photo", second, 0.4 if conflicting else 0.5),
                    )
                ]
                manifest, excluded = io.StringIO(), io.StringIO()
                arguments = (samples, root, manifest, excluded, defaultdict(Counter), {}, {}, defaultdict(list), 1)
                if conflicting:
                    with self.assertRaisesRegex(ValueError, "Identical displayed photo has conflicting labels"):
                        add_samples(*arguments, display_groups=displays)
                else:
                    add_samples(*arguments, display_groups=displays)
                    self.assertEqual([p.name for p in (root / "images/train").iterdir()], ["legacy.jpg"])
                    self.assertEqual(json.loads(manifest.getvalue())["displayed_rgb_sha256"], display)
                    self.assertEqual(json.loads(excluded.getvalue())["reason"], "duplicate_displayed_photo")


class NewAnnotationRulesTests(unittest.TestCase):
    def test_canvas_coordinates_reverse_centered_scaling_after_exif(self):
        raw = {"left": 60, "top": 88.75, "width": 60, "height": 75, "isAI": False}
        pixels = box_pixels(raw, "canvas_600x440", (1600, 900), (900, 1600, 6))
        self.assertEqual(pixels, (160, 100, 320, 300))

    def test_canvas_conversion_rejects_source_coordinates_and_canvas_padding(self):
        raw = {"left": 60, "top": 88.75, "width": 60, "height": 75, "isAI": False}
        for change in ({"isAI": True}, {"coordinateSpace": "source"}, {"top": 20}, {"height": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                box_pixels({**raw, **change}, "canvas_600x440", (1600, 900), (1600, 900, 1))

    def accepted_frame(self):
        final = {
            "boxes": [{"attributeIndex": 1}, {"attributeIndex": 0}],
            "attributes": [{"gender": "雄", "age": "成年"}, {"gender": "雌", "age": "幼体"}],
        }
        frame = {
            "complete": True, "review_evidence": "Reviewed two targets", "display_size": [100, 80],
            "frame_id": None, "ts_ms": None, "boxes": [
                {"box_index": n, "species_id": "s", "species": "鹿", "gender": gender, "age": age,
                 "xyxy": [10+10*n, 10, 25+10*n, 40], "coordinate_evidence": "Reviewed display pixels"}
                for n, (gender, age) in enumerate((("雌性", "幼体"), ("雄性", "成体")))
            ],
        }
        class_ids = {("鹿", "雄性", "成体"): 0, ("鹿", "雌性", "幼体"): 1}
        return frame, {"s": {"finalIdentification": final}}, class_ids, [{"species_ids": ["s"]}]*2

    def test_v15_uses_explicit_box_to_attribute_link(self):
        labels, resolved = reviewed_boxes(*self.accepted_frame())
        self.assertEqual([label[0] for label in labels], [1, 0])
        self.assertEqual([box["attribute_index"] for box in resolved["boxes"]], [1, 0])
        self.assertEqual(resolved["boxes"][0]["association_evidence"], "finalIdentification.boxes[].attributeIndex")

    def test_missing_traits_keep_the_known_field_of_linked_small_classes(self):
        frame, annotations, classes, registry = self.accepted_frame()
        items = annotations["s"]["finalIdentification"]["attributes"]
        del items[0]["gender"]
        items[1]["age"] = "  "
        for box in frame["boxes"]:
            del box["gender"], box["age"]
        classes = {("鹿", "雌性", "无法区分"): 0, ("鹿", "无法区分", "成体"): 1}
        labels, resolved = reviewed_boxes(frame, annotations, classes, registry)
        self.assertEqual([label[0] for label in labels], [0, 1])
        self.assertEqual([(b["gender"], b["age"]) for b in resolved["boxes"]],
                         [("雌性", "无法区分"), ("无法区分", "成体")])
        self.assertEqual(items[1]["age"], "  ")

    def test_absent_items_support_unknown_only_without_a_source_link(self):
        frame, annotations, _, registry = self.accepted_frame()
        final = annotations["s"]["finalIdentification"]
        del final["attributes"]
        for raw, reviewed in zip(final["boxes"], frame["boxes"]):
            del raw["attributeIndex"]
            del reviewed["gender"], reviewed["age"]
        classes = {("鹿", "无法区分", "无法区分"): 0}
        labels, resolved = reviewed_boxes(frame, annotations, classes, registry)
        self.assertEqual([row[0] for row in labels], [0, 0])
        self.assertIsNone(resolved["boxes"][0]["attribute_index"])
        self.assertEqual(resolved["boxes"][0]["association_evidence"], "source_has_no_identification_items")
        final["attributes"] = [{"gender": "雌"}]
        with self.assertRaisesRegex(ValueError, "Missing reviewed attribute index"):
            reviewed_boxes(frame, annotations, classes, registry)

    def test_wrong_api_link_and_conflicting_reviewed_age_fail_closed(self):
        frame, annotations, classes, registry = self.accepted_frame()
        final = annotations["s"]["finalIdentification"]
        frame["boxes"][0]["attribute_index"] = 0
        with self.assertRaisesRegex(ValueError, "disagrees with the API"):
            reviewed_boxes(frame, annotations, classes, registry)
        del frame["boxes"][0]["attribute_index"]
        final["attributes"][1]["age"] = None
        with self.assertRaisesRegex(ValueError, "gender/age disagrees"):
            reviewed_boxes(frame, annotations, classes, registry)
        final["boxes"][0]["attributeIndex"] = 8
        with self.assertRaisesRegex(ValueError, "outside the source identification items"):
            reviewed_boxes(frame, annotations, classes, registry)
        frame["boxes"][0].update(attribute_index=None, association_evidence="Independent review corrected the item")
        _, resolved = reviewed_boxes(frame, annotations, classes, registry)
        self.assertIsNone(resolved["boxes"][0]["attribute_index"])

    def test_extend_registers_missing_traits_without_renumbering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, reviews, new = (root / n for n in ("old.json", "reviews.json", "new.json"))
            entries = [{"id": 0, "name": "鹿", "species": "鹿", "gender": "无法区分", "age": "无法区分"}]
            old.write_text(json.dumps(entries))
            reviews.write_text(json.dumps([
                {"species": "鹿", "species_id": "s", "gender": None, "age": ""},
                {"species": "鹿", "species_id": "s", "age": "成年"},
            ]))
            extend(old, reviews, new)
            rows, keys, _ = load_registry(new)
            self.assertEqual(rows[:1], entries)
            self.assertEqual(keys["鹿", "无法区分", "成体"], 1)

    def test_video_box_membership_uses_frame_id_without_source_time(self):
        frame, annotations, classes, registry = self.accepted_frame()
        del frame["ts_ms"]
        frame["frame_id"] = 30
        for box, estimate in zip(annotations["s"]["finalIdentification"]["boxes"], (1000, 1001)):
            box.update(frameId=30, tsMs=estimate)
        labels, _ = reviewed_boxes(frame, annotations, classes, registry)
        self.assertEqual([label[0] for label in labels], [1, 0])
        frame["frame_id"] = 31
        with self.assertRaisesRegex(ValueError, "off-frame source box"):
            reviewed_boxes(frame, annotations, classes, registry)


class TrainingBoxPolicyTests(unittest.TestCase):
    def test_thresholds_use_resized_pixel_dimensions(self):
        check_training_box(8, 160, (1280, 720))
        for sides, reason in (((7.9, 20), "box_too_small"), ((8, 161), "box_aspect_ratio"),
                              ((0, 20), "invalid_box_geometry")):
            with self.subTest(sides=sides), self.assertRaises(BoxGeometryError) as caught:
                check_training_box(*sides, (1280, 720))
            self.assertEqual(caught.exception.reason, reason)

    def test_historical_sample_with_out_of_bounds_box_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            row = {"image": "clip.jpg", "sha256": "a" * 64, "historical_split": "train",
                   "decision": "training_candidate", "camera_day_from_filename": None,
                   "dimensions": [640, 480], "orientation": 1,
                   "rows": [[0, 0.5, 0.5, 0.1, 0.1], [0, 0.01, 0.5, 0.1, 0.1]]}
            excluded = io.StringIO()
            args = SimpleNamespace(legacy_root=root, legacy_media_cache=None)
            self.assertEqual(list(legacy_samples(args, [row], {}, excluded)), [])
            self.assertEqual(json.loads(excluded.getvalue())["reason"], "invalid_box_geometry")

    def test_anomalous_box_excludes_whole_frame_before_extracting_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "clip.mp4"
            source.write_bytes(b"reviewed source")
            bundle = {"file": {"path": "clip.mp4"}}
            bundle_path = root / "bundle.json"
            bundle_path.write_text(json.dumps(bundle))
            key = resource_key("VIDEO", "clip")
            sha, revision = checksum(source), digest(bundle)
            annotations = {"s": {"finalIdentification": {
                "boxes": [{"frameId": n, "attributeIndex": 0} for n in (0, 1, 1)],
                "attributes": [{"gender": "雌", "age": None}],
            }}}
            review_boxes = [
                {"species_id": "s", "species": "鹿", "box_index": i, "coordinate_evidence": "reviewed",
                 "xyxy": coords}
                for i, coords in enumerate(((10, 10, 50, 50), (10, 10, 50, 50), (10, 10, 13, 15)))
            ]
            frames = [{"frame_id": n, "display_size": [640, 360], "complete": True,
                       "review_evidence": "reviewed", "boxes": boxes}
                      for n, boxes in enumerate((review_boxes[:1], review_boxes[1:]))]
            review = {"type": "VIDEO", "resource_id": "clip", "media_sha256": sha, "bundle_sha256": revision,
                      "split": "train", "group_id": "clip", "frames": frames}
            excluded = io.StringIO()

            def decode(path, chosen, work, *, time_basis, verified_offsets):
                self.assertEqual([frame["frame_id"] for frame in chosen], [0])
                self.assertEqual(verified_offsets, {0: "0"})
                jpeg = work / "frame.jpg"
                Image.new("RGB", (640, 360)).save(jpeg)
                return {0: jpeg}, {0: "0"}

            archive_source = (key, Path("raw/annotations/bundle.json"), bundle_path, source, bundle, annotations, {})
            timing = {("clip", sha, revision, "first_decoded_frame"): ("timing", {0: "0", 1: "33"})}
            with (mock.patch("pbiomon_freeze_dataset.version", return_value=archive_source),
                  mock.patch("pbiomon_freeze_dataset.video_frames", side_effect=decode)):
                samples = list(approved_archive(
                    SimpleNamespace(archive=root), [review], root, [{"species_ids": ["s"]}],
                    {("鹿", "雌性", "无法区分"): 0}, {}, video_timing_index=timing, excluded=excluded,
                ))
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0][5]["reviewed_frame"]["boxes"][0]["age"], "无法区分")
            rejection = json.loads(excluded.getvalue())
            self.assertEqual((rejection["frame_id"], rejection["reason"]), (1, "box_too_small"))


class StagedVideoTests(unittest.TestCase):
    def test_staged_video_allows_frame_freeze_without_local_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            source=root / "original-not-copied.mp4"
            bundle={"file":{"path": source.name}}
            bundle_path=root / "bundle.json"
            bundle_path.write_text(json.dumps(bundle))
            media_sha, revision, approvals_sha = "a"*64, digest(bundle), "b"*64
            key=resource_key("VIDEO", "clip")
            jpeg=root / "staged.jpg"
            Image.new("RGB", (640,360)).save(jpeg)
            manifest=root / "frame-index.jsonl.gz"
            with gzip.open(manifest, "wt", encoding="utf8") as out:
                out.write(json.dumps({"resource_id":"clip","media_sha256":media_sha,"bundle_sha256":revision,
                    "frame_id":7,"display_size":[640,360],"decoded_timestamp_ms":"233.3",
                    "jpeg_path":jpeg.name,"jpeg_sha256":checksum(jpeg)})+"\n")
            (root / "receipt.json").write_text(json.dumps({"status":"archive_video_frames_staged",
                "archive_reviews_sha256":approvals_sha,"frame_count":1,"files":{manifest.name:checksum(manifest)}}))
            inputs=staged_video_inputs(root)
            with self.assertRaisesRegex(ValueError,"do not match the current approvals"):
                staged_video_index(inputs,"c"*64)
            staged=staged_video_index(inputs,approvals_sha)
            annotations={"s":{"finalIdentification":{"boxes":[{"frameId":7,"attributeIndex":0}],
                "attributes":[{"gender":"雌","age":None}]}}}
            frame={"frame_id":7,"display_size":[640,360],"complete":True,"review_evidence":"reviewed frame",
                   "boxes":[{"species_id":"s","species":"鹿","box_index":0,"xyxy":[30,30,90,120],
                             "coordinate_evidence":"verified"}]}
            review={"type":"VIDEO","resource_id":"clip","media_sha256":media_sha,"bundle_sha256":revision,
                    "split":"train","group_id":"clip","frames":[frame]}
            mock_version=(key,Path("raw/annotations/bundle.json"),bundle_path,source,bundle,annotations,{})
            with (mock.patch("pbiomon_freeze_dataset.version",return_value=mock_version),
                  mock.patch("pbiomon_freeze_dataset.video_frames",side_effect=AssertionError("source video was decoded"))):
                samples=list(approved_archive(SimpleNamespace(archive=root),[review],root,[{"species_ids":["s"]}],
                                              {("鹿","雌性","无法区分"):0},{},staged_video=staged))
            self.assertEqual(len(samples),1)
            self.assertEqual(samples[0][5]["video_frame_source"],"archive_staged_verified_jpeg")
            self.assertEqual(samples[0][5]["decoded_timestamp_ms"],"233.3")
            self.assertFalse(source.exists())


class VideoTimingTests(unittest.TestCase):
    def media_commands(self, container_start="0.000000", *, frame_durations=False):
        def run(command, **_options):
            if command[0] == "ffprobe":
                timing = {"frames": [
                    {"best_effort_timestamp_time": "0.041000"},
                    {"best_effort_timestamp_time": "0.090494"},
                ]}
                if "format=start_time" in command[command.index("-show_entries") + 1]:
                    timing["format"] = {"start_time": container_start}
                if frame_durations:
                    self.assertIn("duration_time,pkt_duration_time", command[command.index("-show_entries") + 1])
                    timing["frames"][0]["pkt_duration_time"] = "0.049494"
                    timing["frames"][1]["duration_time"] = "0.067000"
                return SimpleNamespace(stdout=json.dumps(timing), stderr="")
            self.assertEqual(command[0], "ffmpeg")
            Path(command[-1] % 0).touch()
            Path(command[-1] % 1).touch()

        return mock.patch("pbiomon_freeze_dataset.subprocess.run", side_effect=run)

    def test_decoder_time_origin_does_not_change_selected_frame_ids(self):
        frames = [{"frame_id": 1, "ts_ms": 33}, {"frame_id": 0}]
        source = Path("test.mp4")
        with tempfile.TemporaryDirectory() as directory, self.media_commands():
            for basis, expected in (("first_decoded_frame", {0: "0.000000", 1: "49.494000"}),
                                    ("container_start", {0: "41.000000", 1: "90.494000"})):
                work = Path(directory) / basis
                work.mkdir()
                images, offsets = video_frames(source, frames, work, time_basis=basis)
                self.assertEqual(offsets, expected)
                self.assertEqual(list(images), [0, 1])
                self.assertEqual((work / "frames.filter").read_text(), r"select=eq(n\,0)+eq(n\,1)")

    def test_default_timeline_is_relative_to_the_first_decoded_frame(self):
        frames = [{"frame_id": 0, "ts_ms": 0}, {"frame_id": 1, "ts_ms": 49}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands():
            _, offsets = video_frames(Path("test.mp4"), frames, Path(directory))
        self.assertEqual(offsets, {0: "0.000000", 1: "49.494000"})

    def test_missing_container_start_only_leaves_decoder_metadata_empty(self):
        frames = [{"frame_id": 0}, {"frame_id": 1}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands(None):
            images, times = video_frames(Path("test.mp4"), frames, Path(directory), time_basis="container_start")
            self.assertEqual(list(images), [0, 1])
            self.assertEqual(times, {0: None, 1: None})

    def test_frame_end_timeline_extracts_the_labeled_indices_including_the_last_frame(self):
        frames = [{"frame_id": 0, "ts_ms": 49}, {"frame_id": 1, "ts_ms": 116}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands(frame_durations=True):
            work = Path(directory)
            images, times = video_frames(Path("test.mp4"), frames, work, time_basis="frame_end")
            self.assertEqual(times, {0: "49.494000", 1: "116.494000"})
            self.assertEqual(list(images), [0, 1])
            self.assertEqual((work / "frames.filter").read_text(), r"select=eq(n\,0)+eq(n\,1)")

    def test_missing_frame_duration_does_not_block_extraction(self):
        frames = [{"frame_id": 0}, {"frame_id": 1, "ts_ms": 33}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands():
            images, times = video_frames(Path("test.mp4"), frames, Path(directory), time_basis="frame_end")
            self.assertEqual(list(images), [0, 1])
            self.assertEqual(times, {0: None, 1: None})

    def test_missing_frame_id_still_fails_even_with_a_timestamp(self):
        frames = [{"frame_id": 2, "ts_ms": 49}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands() as commands:
            with self.assertRaisesRegex(ValueError, "outside the decoded video"):
                video_frames(Path("test.mp4"), frames, Path(directory))
        self.assertEqual(commands.call_count, 1)

    def test_verified_offsets_select_frames_without_another_probe(self):
        frames = [{"frame_id": 0, "ts_ms": 41}, {"frame_id": 1, "ts_ms": 90}]
        verified = {0: "41", 1: "90.494"}
        with tempfile.TemporaryDirectory() as directory, self.media_commands() as commands:
            images, offsets = video_frames(Path("test.mp4"), frames, Path(directory), verified_offsets=verified)
            self.assertEqual(list(images), [0, 1])
            self.assertEqual(offsets, verified)
            self.assertEqual(commands.call_count, 1)
            self.assertEqual(commands.call_args.args[0][0], "ffmpeg")

    def test_saved_timing_applies_only_to_matching_video_and_annotation_version(self):
        base = {"type": "VIDEO", "resource_id": "sample", "media_sha256": "a"*64, "bundle_sha256": "b"*64}
        for status, basis, audited in (
            ("annotation_reference_review_index_checked", "container_start", [0, [41], 0, 41000, 100, 80]),
            ("actual_frame_end_clock_replays_completed", "frame_end", [0, 41, 0, 41000, 41000, 0]),
        ):
            with self.subTest(basis=basis), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                name, columns = VIDEO_TIMING_REPORTS[status]
                manifest = root / name
                with gzip.open(manifest, "wt") as stream:
                    stream.write(json.dumps({
                        "approval_header": base, "resource_key": resource_key("VIDEO", "sample"),
                        "compatible_time_bases": [], "basis": basis, "status": "frame_end_replay_verified",
                        "frames": [audited],
                    }) + "\n")
                receipt = root / "receipt.json"
                receipt.write_text(json.dumps({"status": status, "frame_fields": columns,
                                              "files": {name: checksum(manifest)}}))
                review = {**base, "video_time_basis": basis, "frames": [{"frame_id": 0, "ts_ms": 41}]}
                _, proofs = verified_video_timing([root], [review])
                self.assertEqual(proofs, {("sample", "a"*64, "b"*64, basis): (checksum(receipt), {0: "41"})})
                for change in ({"bundle_sha256": "c"*64}, {"media_sha256": "c"*64},
                               {"frames": [{"frame_id": 1, "ts_ms": 41}]}):
                    _, mismatched = verified_video_timing([root], [{**review, **change}])
                    self.assertEqual(mismatched, {})
                for frame in ({"frame_id": 0, "ts_ms": 99}, {"frame_id": 0}):
                    _, updated = verified_video_timing([root], [{**review, "frames": [frame]}])
                    self.assertEqual(updated, proofs)


class VerifiedVideoPrefixTests(unittest.TestCase):
    media = "a" * 64
    bundle = "b" * 64
    key = resource_key("VIDEO", "clip")
    frame = {"frame_id": 2, "ts_ms": 85, "display_size": [64, 48]}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.work = root / "work"
        self.work.mkdir()
        export = root / "export"
        export.mkdir()
        self.inputs = verified_prefix_inputs(export)
        self.jpeg = export / "frame.jpg"
        Image.new("RGB", (64, 48)).save(self.jpeg)
        self.jpeg_digest = checksum(self.jpeg)
        self.write_record("video_prefix_timing", {
            "status": "strict_clean_prefix_has_timing_candidates", "media_sha256": self.media,
            "verified_clean_prefix_frames": 3, "resource_evidence": [{
                "resource_key": self.key, "resource_id": "clip", "bundle_sha256": self.bundle,
                "common_time_bases_in_prefix": [], "frames": [{
                    "frame_id": 2, "source_timestamps_ms": [67], "relative_container_us": 85300,
                    "coded_width": 64, "coded_height": 48, "ffmpeg_picture_checksum": "C7AC9AF9",
                    "compatible_time_bases": [],
                }],
            }],
        })
        self.write_record("video_prefix_frame_index", {
            "media_sha256": self.media, "frame_id": 2, "coded_size": [64, 48],
            "source_picture_checksum": "C7AC9AF9", "jpeg_path": self.jpeg.name, "jpeg_sha256": self.jpeg_digest,
            "source_references": [{
                "resource_key": self.key, "resource_id": "clip", "bundle_sha256": self.bundle,
                "raw_source_times_ms": [85], "time_basis_candidates": ["container_start"],
            }],
        })
        timing = self.inputs["video_prefix_timing"]
        receipt = self.inputs["video_prefix_receipt"]
        receipt.write_text(json.dumps({
            "status": "corrupt_video_prefix_feasibility_checked", "files": {timing.name: checksum(timing)},
        }))
        self.header = {
            "status": "prefix_visual_header_and_eval_references_rechecked",
            "prefix_evidence_receipt_sha256": checksum(receipt), "format_rows": [{
                "media_sha256": self.media, "header_outcome": "clean_header_read",
                "streams": [{"rotation_tag": None, "display_matrix_present": False}],
            }],
        }
        self.inputs["video_prefix_header"].write_text(json.dumps(self.header))
        frame_index = self.inputs["video_prefix_frame_index"]
        self.inputs["video_prefix_export_receipt"].write_text(json.dumps({
            "status": "strict_prefix_candidate_jpeg_export_checked",
            "prefix_evidence_receipt_sha256": checksum(receipt),
            "verified_unique_candidate_images": 1, "verified_source_frame_refs": 1,
            "files": {frame_index.name: checksum(frame_index)},
        }))

    def write_record(self, key, row):
        with gzip.open(self.inputs[key], "wt", encoding="utf-8") as output:
            output.write(json.dumps(row) + "\n")

    def test_copies_only_matching_verified_frames(self):
        prefix = verified_prefix_index(self.inputs)[self.media]
        images, times, provenance = copy_verified_video_frames(
            prefix, [self.frame], self.work, self.key, self.bundle, "container_start",
        )
        self.assertEqual(checksum(images[2]), self.jpeg_digest)
        self.assertEqual(times, {2: "85.3"})
        self.assertEqual(provenance[2]["verified_prefix_picture_checksum"], "C7AC9AF9")
        images, times, _ = copy_verified_video_frames(
            prefix, [{**self.frame, "ts_ms": 66}], self.work, self.key, self.bundle, "first_decoded_frame",
        )
        self.assertEqual(checksum(images[2]), self.jpeg_digest)
        self.assertEqual(times, {2: None})
        cases = (
            (self.frame, "c" * 64, "container_start", "annotation revision"),
            ({**self.frame, "frame_id": 3}, self.bundle, "container_start", "outside the verified frames"),
            ({**self.frame, "display_size": [48, 64]}, self.bundle, "container_start", "dimensions disagree"),
        )
        for frame, bundle, basis, error in cases:
            with self.subTest(frame=frame, bundle=bundle, basis=basis), self.assertRaisesRegex(ValueError, error):
                copy_verified_video_frames(prefix, [frame], self.work, self.key, bundle, basis)
        self.jpeg.write_bytes(b"changed frame")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            copy_verified_video_frames(prefix, [self.frame], self.work, self.key, self.bundle, "container_start")

    def test_rejects_unverified_display_orientation(self):
        self.header["format_rows"][0]["streams"][0]["display_matrix_present"] = True
        self.inputs["video_prefix_header"].write_text(json.dumps(self.header))
        with self.assertRaisesRegex(ValueError, "Unverified display orientation"):
            verified_prefix_index(self.inputs)


class VerifiedVideoSegmentTests(unittest.TestCase):
    def test_binds_exported_frames_to_a_successful_idr_replay(self):
        media, bundle, failure = "a" * 64, "b" * 64, "c" * 64
        key = resource_key("VIDEO", "clip")
        anchor, number, timestamp = 8, 10, 333
        segment = {
            "anchor_frame_id": anchor, "last_verified_frame_id": number,
            "strict_decoded_frames": 3, "requested_frames": [number],
        }
        source_frame = {
            "frame_id": number, "source_timestamps_ms": [timestamp], "relative_container_us": 333333,
            "packet_pts": [1, 3], "coded_width": 64, "coded_height": 48,
            "ffmpeg_picture_checksum": "A17FEFA3", "verified_idr_anchor_frame_id": anchor,
            "compatible_time_bases": [],
        }
        resource = {"resource_id": "clip", "resource_key": key, "bundle_sha256": bundle}
        approval = {"type": "VIDEO", "resource_id": "clip", "media_sha256": media, "bundle_sha256": bundle}
        for strict_exit in (0, 1):
            with self.subTest(strict_exit=strict_exit), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = verified_segment_inputs(root)
                jpeg = root / "later.jpg"
                Image.new("RGB", (64, 48)).save(jpeg)
                selection = inputs["video_segment_selection"]
                selection.write_text(json.dumps({"status": "after_error_originals_pinned", "audit_receipt_shas": {media: failure}}))
                source = {
                    "media_sha256": media, "status": "strict_after_error_segments_verified",
                    "all_packet_pts_match_display_order": True, "audit_failure_receipt_sha256": failure,
                    "first_strict_error_boundary": 5, "true_idr_frames": [0, anchor], "verified_segments": [segment],
                    "trials": [{"anchor_frame": anchor, "trials": [{
                        "until_frame": number, "strict_exit": strict_exit, "returned_frames": 3,
                        "source_picture_checksums_match": True, "verified": True,
                    }]}],
                    "verified_source_resources": [{**resource, "common_time_bases": [], "frames": [source_frame]}],
                }
                raw = (json.dumps(source) + "\n").encode()
                source_digest = hashlib.sha256(raw).hexdigest()
                with gzip.open(inputs["video_segment_source_results"], "wb") as stream:
                    stream.write(raw)
                manifest = inputs["video_segment_frame_index"]
                with gzip.open(manifest, "wt", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "media_sha256": media, "frame_id": number, "decoded_coded_size": [64, 48],
                        "packet_pts": [1, 3], "source_picture_checksum": "A17FEFA3", "verified_seek_segment": segment,
                        "jpeg_path": jpeg.name, "jpeg_sha256": checksum(jpeg), "source_segment_result_sha256": source_digest,
                        "source_references": [{"approval_header": approval, "resource_key": key,
                                               "source_timestamps_ms": [timestamp], "compatible_time_bases": ["container_start"]}],
                    }) + "\n")
                inputs["video_segment_export_receipt"].write_text(json.dumps({
                    "status": "strict_idr_later_frame_images_verified", "source_scan_selection_sha256": checksum(selection),
                    "source_segment_receipt_sha256": {media: source_digest}, "source_originals": 1,
                    "reference_images": 1, "source_frame_references": 1, "files": {manifest.name: checksum(manifest)},
                }))
                if strict_exit:
                    with self.assertRaisesRegex(ValueError, "Unverified IDR replay"):
                        verified_segment_index(inputs)
                    continue
                references = verified_segment_index(inputs)[media]
                frame = {"frame_id": number, "ts_ms": timestamp + 100, "display_size": [64, 48]}
                images, times, provenance = copy_verified_video_frames(references, [frame], root, key, bundle, "container_start")
                self.assertEqual(checksum(images[number]), checksum(jpeg))
                self.assertEqual(times, {number: "333.333"})
                self.assertEqual(provenance[number]["video_frame_source"], "verified_segment_jpeg")
                self.assertEqual(provenance[number]["verified_segment_idr_frame_id"], anchor)
                self.assertEqual(provenance[number]["verified_segment_receipt_sha256"], source_digest)


class CompactTrainingVideoTests(unittest.TestCase):
    def sample(self, source, name, split, sha):
        return (name, split, "archive_video", source, [(0, 0.5, 0.5, 0.25, 0.25)], {
            "original_sha256": sha * 64, "group_id": name,
            "reviewed_frame": {"frame_id": 0, "display_size": [3840, 2160]},
        })

    def write_samples(self, stage, samples):
        for split in ("train", "val", "test"):
            for directory in ("images", "labels"):
                (stage / directory / split).mkdir(parents=True)
        manifest = io.StringIO()
        counts = defaultdict(Counter)
        add_samples(samples, stage, manifest, io.StringIO(), counts, {}, {}, defaultdict(list), 1,
                    compact_train_video=True)
        return [json.loads(line) for line in manifest.getvalue().splitlines()], counts

    def test_compact_frames_keep_full_resolution_identity_and_evaluation_jpegs(self):
        def encode(source, target, display_size, stored_size):
            self.assertEqual(display_size, (3840, 2160))
            self.assertEqual(stored_size, (640, 360))
            target.write_bytes(b"The training inputs have the same pixels")

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "pbiomon_freeze_dataset.write_lossless_training_frame", side_effect=encode,
        ) as writer:
            stage = Path(directory)
            sources = {split: stage / f"{split}.jpg" for split in ("first", "second", "val", "test")}
            for name, source in sources.items():
                source.write_bytes(name.encode())
            rows, counts = self.write_samples(stage, [
                self.sample(sources[name], name, split, sha)
                for name, split, sha in (
                    ("first", "train", "a"), ("second", "train", "b"), ("val", "val", "c"), ("test", "test", "d"),
                )
            ])
            self.assertEqual(len(rows), 4)
            self.assertEqual(writer.call_count, 2)
            self.assertEqual(counts["compact_training_video"]["frames"], 2)
            first, second, val, test = rows
            self.assertEqual(first["image_sha256"], second["image_sha256"])
            for row in (first, second):
                self.assertEqual(row["stored_image_size"], [640, 360])
                self.assertTrue(row["image"].endswith(".webp"))
                self.assertEqual(row["reference_jpeg_sha256"], checksum(sources[row["key"]]))
            for row in (val, test):
                self.assertTrue(row["image"].endswith(".jpg"))
                self.assertEqual(row["image_sha256"], checksum(sources[row["key"]]))

    def test_compaction_does_not_hide_an_exact_image_in_a_held_out_split(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "pbiomon_freeze_dataset.write_lossless_training_frame",
            side_effect=lambda source, target, *_: target.write_bytes(b"compact training data"),
        ):
            stage = Path(directory)
            source = stage / "same-full-resolution.jpg"
            source.write_bytes(b"same full resolution data")
            with self.assertRaisesRegex(ValueError, "crosses held-out splits"):
                self.write_samples(stage, [
                    self.sample(source, "train", "train", "a"),
                    self.sample(source, "test", "test", "b"),
                ])
