#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h115_scale_behavior import analyze, paired_model_summary


def arm(persistent_correct: int, transient: bool) -> list[dict]:
    rows = []
    for index in range(48):
        expected = "red" if index % 2 == 0 else "blue"
        correct_limit = 8 if transient else persistent_correct
        rows.append(
            {
                "group_id": f"binding_{index:04d}",
                "task_type": "attribute_tracking",
                "expected_answer": expected,
                "parsed_answer": expected if index < correct_limit else "green",
            }
        )
        rows.append(
            {
                "group_id": f"binding_{index:04d}",
                "task_type": "spatial_tracking",
                "expected_answer": "left" if index % 2 == 0 else "right",
                "parsed_answer": "right",
            }
        )
    return rows


class H115ScaleBehaviorTests(unittest.TestCase):
    def test_gate_and_interaction(self) -> None:
        rows = {
            "qwen3_vl_2b_instruct": {
                "transient": arm(8, True),
                "persistent": arm(4, False),
            },
            "qwen3_vl_32b_instruct": {
                "transient": arm(8, True),
                "persistent": arm(40, False),
            },
        }
        result = analyze(rows, seed=1, resamples=2000)
        self.assertFalse(result["endpoints"]["qwen3_2b_pointer_use_gate"])
        self.assertTrue(result["endpoints"]["qwen3_32b_pointer_use_gate"])
        self.assertTrue(result["endpoints"]["behavioral_scale_interaction_ci_excludes_zero"])

    def test_parse_gate(self) -> None:
        transient = arm(8, True)
        persistent = arm(40, False)
        for row in persistent:
            if row["task_type"] == "attribute_tracking" and row["group_id"] < "binding_0004":
                row["parsed_answer"] = None
        summary = paired_model_summary(transient, persistent)
        self.assertFalse(summary["gates"]["attribute_parse_rates_ge_95pct"])
        self.assertIn("invalid_parse_coverage", summary["limitation_classification"])


if __name__ == "__main__":
    unittest.main()
