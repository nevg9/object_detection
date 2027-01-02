"""Check source-specific anti-inversion even when pooled classes are abundant."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_repack_canonical_dataset import _ConnectedGroups
from pbiomon_source_split import Capture, choose_source_groups, split_counts

VIDEO = "archive_video"
PHOTO = "archive_photo"
DEER = ("梅花鹿", "雌性", "成体")
GORAL = ("中华斑羚", "无法区分", "亚成体")


def capture(n, label, origin=VIDEO):
    group = Capture()
    for _ in range(n):
        group.add_frame(origin, [label])
    return group


class TestSourceSplit(unittest.TestCase):
    def test_pooled_photo_support_does_not_empty_either_video_training_slice(self):
        groups = {f"photo-{i}": capture(10, [DEER, GORAL][i % 2], PHOTO) for i in range(500)}
        for name, label, n, boxes in (("鹿", DEER, 49, 533), ("斑羚", GORAL, 18, 135)):
            for i in range(n):
                groups[name + str(i)] = capture(boxes // n + (i < boxes % n), label)
        old = {k for k in groups if not k.startswith("photo") and k != "鹿48"}
        self.assertTrue(any(r["boxes"]["train"] == 0 for r in split_counts(groups, old)))
        selected, report, rows = choose_source_groups(groups)
        self.assertEqual(selected, choose_source_groups(dict(reversed(list(groups.items()))))[0])
        self.assertEqual(report["inverted_slices_test_gt_train"], {"images": 0, "boxes": 0, "groups": 0})
        for row in rows:
            if row["origin"] == VIDEO:
                for unit in ("images", "boxes", "groups"):
                    train, test = row[unit]["train"], row[unit]["test"]
                    self.assertGreater(test, 0)
                    self.assertLessEqual(test * 5, train + test)

    def test_count_multi_animal_frames_once_but_reject_concentrated_boxes(self):
        groups = {str(i): capture(1, DEER) for i in range(100)}
        mixed = Capture()
        mixed.add_frame(VIDEO, [DEER] * 100 + [("梅花鹿", "雄性", "成体")])
        groups["crowd"] = mixed
        for i in range(100):
            groups[f"m{i}"] = capture(1, ("梅花鹿", "雄性", "成体"))
        self.assertEqual(mixed.images[VIDEO, "species", "梅花鹿"], 1)
        self.assertEqual(mixed.boxes[VIDEO, "species", "梅花鹿"], 101)
        selected, _, _ = choose_source_groups(groups, blocked={"m3"})
        self.assertNotIn("crowd", selected)
        self.assertNotIn("m3", selected)

    def test_single_capture_and_cross_library_links_stay_in_train(self):
        graph = _ConnectedGroups({"lock"})
        def add(origin, name, sha, **other):
            return graph.add_frame({"origin": origin, "group_id": name, "original_sha256": sha, **other}, [DEER])

        legacy = add("legacy", "a", "same")
        second = add(PHOTO, "b", "same", capture_link_group="link")
        clip = add(VIDEO, "c", "video", capture_link_group="link")
        locked = add("legacy", "d", "lock")
        groups, blocked = graph.connected()
        self.assertEqual({graph.root(legacy), graph.root(second), graph.root(clip)}, {graph.root(legacy)})
        self.assertEqual(blocked, {graph.root(legacy), graph.root(locked)})
        groups["only-video"] = capture(100, GORAL)
        selected, report, _ = choose_source_groups(groups, blocked)
        self.assertFalse(selected)
        self.assertGreater(report["test_image_shortfall"], 0)

    def test_mixed_groups_debit_both_source_budgets_and_protect_rare_classes(self):
        groups = {}
        for i in range(20):
            group = capture(2, DEER)
            group.add_frame(PHOTO, [DEER])
            groups[i] = group
        groups["tiny"] = capture(3, GORAL)
        selected, report, _ = choose_source_groups(groups)
        self.assertNotIn("tiny", selected)
        self.assertEqual(len(selected), 2)
        self.assertEqual(report["test_images_by_source"], {VIDEO: 4, PHOTO: 2})
        for bad in (0, -1, True, float("nan"), 1.01):
            with self.assertRaises(ValueError):
                choose_source_groups(groups, max_test_ratio=bad)


if __name__ == "__main__":
    unittest.main()
