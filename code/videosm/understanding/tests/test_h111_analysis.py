#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h111_h15_crossover import analyze


def make_result(profile: str, conditions: dict[str, int]) -> dict[str, object]:
    rows = []
    for index in range(24):
        baseline = index >= 13
        for condition, repairs in conditions.items():
            patched = baseline or index < repairs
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
    return {
        "condition_profile": profile,
        "num_groups": 24,
        "num_completed_groups": 24,
        "failures": [],
        "rows": rows,
    }


class H111AnalysisTests(unittest.TestCase):
    def test_synthetic_crossover(self) -> None:
        h15 = make_result(
            "h111",
            {
                "h15_matched_a4": 10,
                "h15_shuffled_same_a4": 2,
                "h15_shuffled_opposite_a4": 0,
                "h15_matched_a1": 3,
            },
        )
        h23 = make_result("h19", {"candidate_matched_a4": 5})
        result = analyze(h15, h23, seed=1, resamples=2000)
        self.assertTrue(result["endpoints"]["h15_rescue_replication"])
        self.assertTrue(result["endpoints"]["h15_over_h23_generation"])
        self.assertTrue(result["endpoints"]["h15_semantic_donor_specificity"])
        self.assertTrue(result["endpoints"]["functional_crossover"])


if __name__ == "__main__":
    unittest.main()
