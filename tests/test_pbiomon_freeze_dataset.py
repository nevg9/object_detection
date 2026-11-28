"""Check the video timestamp reference used during dataset export."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_freeze_dataset import video_frames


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
