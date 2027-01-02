"""Check source-specific anti-inversion even when pooled classes are abundant."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_repack_canonical_dataset import _ConnectedGroups, _stage2_plans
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
    def test_distinct_inner_and_transfer_assignments_keep_detector_training_out_of_test(self):
        graph = _ConnectedGroups({"blocked"})
        original = {}
        for i in range(200):
            origin = VIDEO if i < 100 else "legacy"
            group = graph.add_frame({"origin": origin, "group_id": str(i),
                                     "original_sha256": "blocked" if i == 100 else str(i)},
                                    [DEER, DEER] if i < 80 else [GORAL])
            original[group] = "test" if i < 80 else "train"
        # A second node from the same video must stay with its parent.
        node = graph.add_frame({"origin": VIDEO, "group_id": "linked", "original_sha256": "0"}, [DEER])
        original[node] = "test"
        groups, locked = graph.connected()
        prior = {graph.root(n) for n, split in original.items() if split == "test"}
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            plan = _stage2_plans(stage, groups, locked, prior, graph, original, 0.2)
            with gzip.open(stage / "groups.jsonl.gz", "rt") as stream:
                assignments = [json.loads(line) for line in stream]
            counts = json.loads((stage / "inner-counts.json").read_bytes())
        self.assertTrue(all("validation" in r["boxes"] and "test" not in r["boxes"] for r in counts))
        self.assertEqual(plan["inner"]["image_transitions"]["test_to_test"], 81)
        self.assertGreater(plan["inner"]["boxes"]["validation"], 0)
        self.assertEqual(plan["inner"]["boxes"]["test"], 161)
        self.assertGreater(plan["transfer"]["image_transitions"]["test_to_train"], 0)
        self.assertGreater(plan["transfer"]["boxes"]["test"], 0)
        self.assertEqual(sum(plan["transfer"]["boxes"].values()), 281)
        seen = {}
        for row in assignments:
            pair = (row["inner"], row["transfer"])
            self.assertEqual(seen.setdefault(tuple(row["connected_group"]), pair), pair)
            self.assertEqual(row["inner"] == "test", row["original"] == "test")
            if row["original"] == "train":
                self.assertEqual(row["transfer"], "train")
            if row["blocked"]:
                self.assertEqual(pair, ("train", "train"))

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
