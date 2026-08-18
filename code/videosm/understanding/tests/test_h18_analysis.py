#!/usr/bin/env python3
"""Tests for H1.8 control-analysis helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h18_controls import donor_values, head_specificity, marker_differences


class H18AnalysisTests(unittest.TestCase):
    def test_marker_head_specificity(self) -> None:
        def result(candidate: float, control: float):
            scores = []
            for layer, head in [(19, 23), (19, 0), (19, 12), (19, 27)]:
                value = candidate if head == 23 else control
                scores.append({"layer": layer, "head": head, "score": value})
            return {"group_scores": [{"group_id": "g0", "scores": scores}]}

        differences = marker_differences(result(0.0, 0.0), result(1.0, 0.0))
        specificity = head_specificity(
            differences,
            [(19, 0), (19, 12), (19, 27)],
            seed=1,
            resamples=100,
        )
        self.assertEqual(specificity["candidate_minus_control"]["mean"], 1.0)

    def test_donor_value_filter(self) -> None:
        result = {
            "rows": [
                {"group_id": "g0", "mode": "matched_forward", "layer": 19, "head": 23, "effect": 0.5},
                {"group_id": "g0", "mode": "matched_reverse", "layer": 19, "head": 23, "effect": 1.0},
            ]
        }
        self.assertEqual(donor_values(result, "matched_forward"), {"g0": 0.5})


if __name__ == "__main__":
    unittest.main()
