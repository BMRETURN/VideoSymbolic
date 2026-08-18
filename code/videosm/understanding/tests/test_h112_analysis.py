#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h112_necessity import analyze
from probe_generation_necessity import CONDITIONS


class H112AnalysisTests(unittest.TestCase):
    def test_synthetic_necessity(self) -> None:
        damage_counts = {condition: 1 for condition in CONDITIONS}
        damage_counts.update({"reverse_h15": 7, "reverse_h23": 6, "reverse_joint_h15_h23": 10})
        rows = []
        for index in range(48):
            baseline = index < 45
            for condition in CONDITIONS:
                patched = baseline and index >= damage_counts[condition]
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
                "direction": "persistent_recipient_transient_donor",
                "num_groups": 48,
                "num_completed_groups": 48,
                "failures": [],
                "rows": rows,
            },
            seed=1,
            resamples=2000,
        )
        self.assertTrue(result["endpoints"]["h15_necessity"])
        self.assertTrue(result["endpoints"]["h23_necessity"])
        self.assertTrue(result["endpoints"]["joint_necessity"])
        self.assertTrue(result["endpoints"]["joint_head_specificity"])

    def test_all_zero_is_not_called_redundancy(self) -> None:
        rows = []
        for index in range(48):
            baseline = index < 45
            for condition in CONDITIONS:
                rows.append(
                    {
                        "group_id": f"g{index:02d}",
                        "condition": condition,
                        "baseline_correct": baseline,
                        "patched_correct": baseline,
                        "baseline_parsed": "red" if baseline else "blue",
                        "patched_parsed": "red" if baseline else "blue",
                        "hook_patches": 1,
                    }
                )
        result = analyze(
            {
                "direction": "persistent_recipient_transient_donor",
                "num_groups": 48,
                "num_completed_groups": 48,
                "failures": [],
                "rows": rows,
            },
            seed=1,
            resamples=100,
        )
        self.assertEqual(result["interaction_audit"]["classification"], "no_detectable_necessity")


if __name__ == "__main__":
    unittest.main()
