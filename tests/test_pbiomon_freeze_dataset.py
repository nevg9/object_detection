"""Check video timing, compact training frames, and capture groups during export."""

from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_freeze_dataset import (
    add_samples, capture_link_groups, freeze, photo_identity_groups, validate_capture_splits, video_frames,
)
from pbiomon_sync import resource_key
from pbiomon_train import checksum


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


class VideoTimingTests(unittest.TestCase):
    def media_commands(self, container_start="0.000000"):
        def run(command, **_options):
            if command[0] == "ffprobe":
                timing = {"frames": [
                    {"best_effort_timestamp_time": "0.041000"},
                    {"best_effort_timestamp_time": "0.090494"},
                ]}
                if "format=start_time" in command[command.index("-show_entries") + 1]:
                    timing["format"] = {"start_time": container_start}
                return SimpleNamespace(stdout=json.dumps(timing), stderr="")
            self.assertEqual(command[0], "ffmpeg")
            Path(command[-1] % 0).touch()
            Path(command[-1] % 1).touch()

        return mock.patch("pbiomon_freeze_dataset.subprocess.run", side_effect=run)

    def test_explicit_container_timeline_validates_the_same_frame_indices(self):
        frames = [{"frame_id": 1, "ts_ms": 90}, {"frame_id": 0, "ts_ms": 41}]
        source = Path("test.mp4")
        with tempfile.TemporaryDirectory() as directory, self.media_commands():
            work = Path(directory)
            with self.assertRaisesRegex(ValueError, "timestamp disagrees"):
                video_frames(source, frames, work)
            images, offsets = video_frames(source, frames, work, time_basis="container_start")
            self.assertEqual(offsets, {0: "41.000000", 1: "90.494000"})
            self.assertEqual(list(images), [0, 1])

    def test_default_timeline_is_relative_to_the_first_decoded_frame(self):
        frames = [{"frame_id": 0, "ts_ms": 0}, {"frame_id": 1, "ts_ms": 49}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands():
            _, offsets = video_frames(Path("test.mp4"), frames, Path(directory))
        self.assertEqual(offsets, {0: "0.000000", 1: "49.494000"})

    def test_explicit_container_timeline_requires_its_start_time(self):
        frames = [{"frame_id": 0, "ts_ms": 41}]
        with tempfile.TemporaryDirectory() as directory, self.media_commands(None) as commands:
            with self.assertRaisesRegex(ValueError, "Missing container_start timestamp"):
                video_frames(Path("test.mp4"), frames, Path(directory), time_basis="container_start")
        self.assertEqual(commands.call_count, 1)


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
