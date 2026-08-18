#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h114_token_locus import analyze
from probe_residual_token_locus import condition_specs, parse_layers


class H114TokenLocusTests(unittest.TestCase):
    def test_condition_position_counts(self) -> None:
        video = np.arange(2, 514, dtype=np.int64)
        specs = {row["condition"]: row for row in condition_specs(video, 578)}
        self.assertEqual(len(specs), 12)
        self.assertEqual(len(specs["l19_video_all"]["positions"]), 512)
        self.assertEqual(len(specs["l19_video_early_quarter"]["positions"]), 128)
        self.assertEqual(len(specs["l19_video_late_three_quarters"]["positions"]), 384)
        self.assertEqual(len(specs["l19_final_token"]["positions"]), 1)

    def test_dynamic_core_conditions(self) -> None:
        video = np.arange(2, 394, dtype=np.int64)
        specs = condition_specs(video, 578, layers=[28, 44, 63], include_middle_controls=False)
        self.assertEqual(len(specs), 9)
        self.assertEqual({row["layer"] for row in specs}, {28, 44, 63})
        self.assertEqual(len(specs[0]["positions"]), 392)
        self.assertEqual(parse_layers("28,44,63"), [28, 44, 63])

    def test_synthetic_screen_selects_video_locus(self) -> None:
        video = np.arange(2, 514, dtype=np.int64)
        specs = condition_specs(video, 578)
        rows = []
        for index in range(24):
            baseline = True
            transient = not (index < 8)
            for spec in specs:
                condition = spec["condition"]
                damages = 0
                if condition.endswith("full_sequence"):
                    damages = 8
                elif condition == "l19_video_all":
                    damages = 6
                elif condition == "l19_video_late_three_quarters":
                    damages = 5
                patched = baseline and index >= damages
                if condition.endswith("full_sequence"):
                    patched = transient
                parsed = "red" if patched else ["blue", "green", "purple"][index % 3]
                rows.append(
                    {
                        "group_id": f"binding_{index:04d}",
                        "condition": condition,
                        "num_positions": len(spec["positions"]),
                        "baseline_correct": baseline,
                        "transient_reference_correct": transient,
                        "baseline_parsed": "red" if baseline else "blue",
                        "transient_reference_parsed": "red" if transient else parsed,
                        "patched_correct": patched,
                        "patched_parsed": parsed,
                        "matches_transient_reference": condition.endswith("full_sequence"),
                        "hook_patches": 1,
                    }
                )
        result = analyze(
            {
                "surface": "decoder_layer_input_residual",
                "num_groups": 24,
                "num_completed_groups": 24,
                "failures": [],
                "rows": rows,
            }
        )
        self.assertTrue(result["positive_control_valid"])
        self.assertIsNotNone(result["selected_candidate"])
        self.assertTrue(result["selected_candidate"]["condition"].endswith("full_sequence"))


if __name__ == "__main__":
    unittest.main()
