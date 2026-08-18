#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h110_amplified_rescue import analyze, paired_attribute_behavior


CONDITIONS = [
    "candidate_matched_a4",
    "candidate_shuffled_same_a4",
    "candidate_shuffled_opposite_a4",
    "candidate_matched_a1",
    "bottom_L19H0_matched_a4",
    "bottom_L19H12_matched_a4",
    "bottom_L19H27_matched_a4",
    "random_L19H15_matched_a4",
    "random_L19H19_matched_a4",
    "random_L19H8_matched_a4",
]


def behavior_rows(correct_count: int) -> list[dict[str, object]]:
    return [
        {
            "group_id": f"g{index:02d}",
            "task_type": "attribute_tracking",
            "parsed_answer": "red" if index < correct_count else "blue",
            "expected_answer": "red",
        }
        for index in range(48)
    ]


class H110AnalysisTests(unittest.TestCase):
    def test_paired_behavior(self) -> None:
        result = paired_attribute_behavior(behavior_rows(20), behavior_rows(35))
        self.assertEqual(result["persistent_only"], 15)
        self.assertEqual(result["transient_only"], 0)

    def test_synthetic_confirmatory_success(self) -> None:
        rows = []
        for index in range(48):
            baseline = index >= 25
            for condition in CONDITIONS:
                patched = baseline
                if condition in {"candidate_matched_a4", "candidate_shuffled_same_a4"} and index < 8:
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
            {
                "condition_profile": "h110",
                "num_groups": 48,
                "num_completed_groups": 48,
                "failures": [],
                "rows": rows,
            },
            behavior_rows(20),
            behavior_rows(35),
            seed=1,
            resamples=1000,
        )
        self.assertTrue(result["endpoints"]["amplified_rescue_replication"])
        self.assertTrue(result["endpoints"]["same_strength_head_specificity"])
        self.assertTrue(result["endpoints"]["same_strength_semantic_specificity"])
        self.assertTrue(result["interpretation_guardrails"]["single_head_specificity_supported"])


if __name__ == "__main__":
    unittest.main()
