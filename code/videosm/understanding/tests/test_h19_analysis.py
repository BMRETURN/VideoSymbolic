#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h19_generation_rescue import analyze, exact_sign_test


CONDITIONS = [
    "candidate_matched_a1",
    "candidate_shuffled_same_a1",
    "candidate_shuffled_opposite_a1",
    "candidate_matched_a2",
    "candidate_matched_a4",
    "bottom_L19H0_matched_a1",
    "bottom_L19H12_matched_a1",
    "bottom_L19H27_matched_a1",
    "random_L19H15_matched_a1",
    "random_L19H19_matched_a1",
    "random_L19H8_matched_a1",
]


class H19AnalysisTests(unittest.TestCase):
    def test_exact_sign_test(self) -> None:
        self.assertAlmostEqual(exact_sign_test(5, 0)["one_sided_p"], 0.03125)
        self.assertAlmostEqual(exact_sign_test(5, 0)["two_sided_p"], 0.0625)
        self.assertEqual(exact_sign_test(0, 0)["one_sided_p"], 1.0)

    def test_synthetic_confirmatory_success(self) -> None:
        rows = []
        for index in range(24):
            baseline = index >= 13
            for condition in CONDITIONS:
                patched = baseline
                if condition in {"candidate_matched_a1", "candidate_shuffled_same_a1"} and index < 6:
                    patched = True
                rows.append(
                    {
                        "group_id": f"g{index:02d}",
                        "condition": condition,
                        "baseline_correct": baseline,
                        "patched_correct": patched,
                        "baseline_parsed": "red" if baseline else "blue",
                        "patched_parsed": "red" if patched else "blue",
                        "hook_patches": 1,
                    }
                )
        result = analyze(
            {"num_groups": 24, "num_completed_groups": 24, "failures": [], "rows": rows},
            seed=1,
            resamples=1000,
        )
        self.assertTrue(result["endpoints"]["behavioral_rescue"])
        self.assertTrue(result["endpoints"]["head_specificity"])
        self.assertTrue(result["endpoints"]["semantic_donor_specificity"])


if __name__ == "__main__":
    unittest.main()
