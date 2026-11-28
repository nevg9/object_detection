"""Check video timing and reviewed capture groups during dataset export."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_freeze_dataset import add_samples, capture_link_groups, validate_capture_splits, video_frames
from pbiomon_sync import resource_key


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
