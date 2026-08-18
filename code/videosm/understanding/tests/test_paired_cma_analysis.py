#!/usr/bin/env python3
"""Tests for paired CMA statistical helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_paired_cma import (
    behavior_comparison,
    bootstrap_mean_ci,
    direction_stratification,
    group_score_maps,
    paired_metric,
)


class PairedCmaAnalysisTests(unittest.TestCase):
    def test_bootstrap_interval_tracks_positive_effect(self) -> None:
        result = bootstrap_mean_ci(np.array([1.0, 2.0, 3.0, 4.0]), seed=7, resamples=10_000)
        self.assertAlmostEqual(result["mean"], 2.5)
        self.assertGreater(result["ci_low"], 0)

    def test_behavior_pairing_and_mcnemar(self) -> None:
        transient = []
        persistent = []
        for index in range(8):
            expected = "red"
            transient.append(
                {
                    "sample_id": f"s{index}",
                    "task_type": "attribute_tracking",
                    "expected_answer": expected,
                    "parsed_answer": "blue",
                }
            )
            persistent.append(
                {
                    "sample_id": f"s{index}",
                    "task_type": "attribute_tracking",
                    "expected_answer": expected,
                    "parsed_answer": expected,
                }
            )
        result = behavior_comparison(transient, persistent)["attribute_tracking"]
        self.assertEqual(result["persistent_only"], 8)
        self.assertLess(result["mcnemar_exact_two_sided_p"], 0.05)

    def test_group_score_pairing(self) -> None:
        transient = group_score_maps(
            {"group_scores": [{"group_id": "g0", "scores": [{"layer": 19, "head": 23, "score": 1.0}]}]}
        )
        persistent = group_score_maps(
            {"group_scores": [{"group_id": "g0", "scores": [{"layer": 19, "head": 23, "score": 2.0}]}]}
        )
        result = paired_metric(
            transient,
            persistent,
            lambda scores: scores[(19, 23)],
            seed=3,
            resamples=100,
        )
        self.assertEqual(result["difference"]["mean"], 1.0)

        direction = direction_stratification(
            transient,
            persistent,
            [{"group_id": "g0", "a1_selection": "left"}],
            lambda scores: scores[(19, 23)],
            seed=3,
            resamples=100,
        )
        self.assertEqual(direction["left"]["difference"]["mean"], 1.0)
        self.assertEqual(direction["right"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
