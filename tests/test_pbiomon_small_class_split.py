"""Unit tests for anti-inversion group selection in pbiomon_small_class_split."""

from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pbiomon_small_class_split import Group, choose_test_groups


def _by_class(report):
    return {row["class"]: row for row in report["class_counts"]}


class SmallClassSplitAntiInversionTests(unittest.TestCase):
    def test_single_or_two_giant_groups_stay_in_train_when_over_cap(self):
        # Class has 50 images split into two oversized groups (30 and 20); both exceed
        # max_allowed = int(50 * 0.20) = 10, so both must remain in train (0 test).
        groups = {
            "giant_a": Group(30, Counter(rare=30)),
            "giant_b": Group(20, Counter(rare=20)),
            **{f"bg_{i:03d}": Group(1, Counter(common=1)) for i in range(500)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertNotIn("giant_a", chosen)
        self.assertNotIn("giant_b", chosen)
        bc = _by_class(report)
        self.assertEqual(bc["rare"]["train"], 50)
        self.assertEqual(bc["rare"]["test"], 0)
        self.assertEqual(report["max_test_ratio"], 0.20)
        self.assertEqual(report["oversized_groups_kept_in_train"], 2)
        self.assertGreaterEqual(report["classes_protected_by_max_test_ratio"], 1)
        self.assertEqual(report["inverted_classes_test_gt_train"], 0)

    def test_ground_tit_pattern_29_16_5_1_avoids_inversion(self):
        # Mirrors the real 地山雀成体 (29/16/5/1 = 51) failure mode where old logic put 50 into test.
        groups = {
            "a_giant_29": Group(29, Counter(tit=29)),
            "b_big_16": Group(16, Counter(tit=16)),
            "c_mid_5": Group(5, Counter(tit=5)),
            "d_one_1": Group(1, Counter(tit=1)),
            **{f"bg_{i:03d}": Group(1, Counter(common=1)) for i in range(1000)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertNotIn("a_giant_29", chosen)
        self.assertNotIn("b_big_16", chosen)
        self.assertIn("c_mid_5", chosen)
        self.assertIn("d_one_1", chosen)
        bc = _by_class(report)
        self.assertEqual(bc["tit"]["train"], 45)
        self.assertEqual(bc["tit"]["test"], 6)
        self.assertLessEqual(bc["tit"]["test"] / bc["tit"]["total"], 0.20)
        self.assertEqual(report["inverted_classes_test_gt_train"], 0)

    def test_dollarbird_pattern_52_11_keeps_52_in_train_and_11_in_test(self):
        # Mirrors the real 三宝鸟成体 (52/11 = 63) failure mode where old logic put 52 into test.
        groups = {
            "a_giant_52": Group(52, Counter(bird=52)),
            "z_small_11": Group(11, Counter(bird=11)),
            **{f"bg_{i:03d}": Group(1, Counter(common=1)) for i in range(1000)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertNotIn("a_giant_52", chosen)
        self.assertIn("z_small_11", chosen)
        bc = _by_class(report)
        self.assertEqual(bc["bird"]["train"], 52)
        self.assertEqual(bc["bird"]["test"], 11)
        self.assertLessEqual(bc["bird"]["test"] / bc["bird"]["total"], 0.20)
        self.assertEqual(report["inverted_classes_test_gt_train"], 0)

    def test_four_to_nine_class_capped_at_one_test_image(self):
        # For 4 <= total <= 9 with max_test_ratio=0.20, max_allowed = max(1, int(total * 0.20)) = 1.
        groups = {
            "g_two": Group(2, Counter(small8=2)),
            "g_one_a": Group(1, Counter(small8=1)),
            "g_one_b": Group(1, Counter(small8=1)),
            "g_four": Group(4, Counter(small8=4)),
            **{f"bg_{i:03d}": Group(1, Counter(common=1)) for i in range(200)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        bc = _by_class(report)
        self.assertEqual(bc["small8"]["test"], 1)
        self.assertEqual(bc["small8"]["train"], 7)
        self.assertNotIn("g_two", chosen)
        self.assertNotIn("g_four", chosen)

    def test_pass2_prefers_smaller_groups_and_rejects_negative_overshoot(self):
        # deer total = 100 -> target = 10, max_allowed = 20.
        # Add 200 single-image common groups so global budget = 300 // 10 = 30 (plenty of room
        # for deer's a_seven if Pass 2 failed to reject negative overshoot).
        # Pass 1 takes "z_one" (1). Pass 2 tries remaining deer groups sorted by deer count:
        #   "m_six" (6) -> tested=7 (|7-10|=3 < |1-10|=9, accepted)
        #   "a_seven" (7) -> would give 14 (|14-10|=4 >= |7-10|=3, rejected for negative overshoot!)
        #   "b_eight" (8) -> would give 15 (|15-10|=5 >= 3, rejected!)
        # Pass 3 then fills the remaining global budget from 1-image common groups, not a_seven.
        groups = {
            "a_seven": Group(7, Counter(deer=7)),
            "b_eight": Group(8, Counter(deer=8)),
            "m_six": Group(6, Counter(deer=6)),
            "z_one": Group(1, Counter(deer=1)),
            "train_bulk": Group(78, Counter(deer=78)),
            **{f"c_{i:03d}": Group(1, Counter(common=1)) for i in range(200)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertIn("z_one", chosen)
        self.assertIn("m_six", chosen)
        self.assertNotIn("a_seven", chosen)
        self.assertNotIn("b_eight", chosen)
        bc = _by_class(report)
        self.assertEqual(bc["deer"]["test"], 7)
        self.assertEqual(bc["deer"]["train"], 93)
        self.assertEqual(report["test_image_shortfall"], 0)

    def test_pass3_fills_smallest_groups_first_and_protects_cooccurring_rare_class(self):
        # Global budget = 1100 // 10 = 110.
        # A giant mixed group ("a_mixed_giant": 50 common + 4 rare) has lexicographically
        # smallest key, but must NOT be dragged into test in Pass 3:
        #   1) rare total = 10 -> max_allowed = 2, so rare=4 is blocked outright.
        #   2) Even for a borderline mixed group ("b_mixed_mid": 40 common + 2 rare),
        #      Pass 3 must try 1-image common groups before larger mixed groups, and
        #      once rare hits its cap (2), any other mixed group containing rare is blocked.
        groups = {
            "a_mixed_giant": Group(50, Counter(common=50, rare=4)),
            "b_mixed_mid": Group(40, Counter(common=40, rare=2)),
            "c_rare_one_1": Group(1, Counter(rare=1)),
            "d_rare_one_2": Group(1, Counter(rare=1)),
            "e_rare_two": Group(2, Counter(rare=2)),
            **{f"z_small_{i:04d}": Group(1, Counter(common=1)) for i in range(1006)},
        }
        chosen, report = choose_test_groups(groups, {}, 0)
        self.assertNotIn("a_mixed_giant", chosen)
        self.assertNotIn("b_mixed_mid", chosen)
        bc = _by_class(report)
        self.assertLessEqual(bc["rare"]["test"], 2)
        self.assertEqual(bc["rare"]["total"], 10)
        self.assertGreaterEqual(bc["rare"]["train"], 8)
        self.assertEqual(report["test_image_shortfall"], 0)
        self.assertLessEqual(report["max_observed_test_ratio"], 0.20)
        self.assertEqual(report["inverted_classes_test_gt_train"], 0)

    def test_invalid_max_test_ratio_raises(self):
        groups = {"g": Group(10, Counter(fox=10))}
        for bad in (0.0, -0.1, 1.5, float("nan"), True):
            with self.assertRaises(ValueError):
                choose_test_groups(groups, {}, 0, max_test_ratio=bad)


if __name__ == "__main__":
    unittest.main()
