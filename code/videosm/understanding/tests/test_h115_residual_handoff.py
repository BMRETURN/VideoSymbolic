#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h115_residual_handoff import analyze
from probe_residual_token_locus import condition_specs


class H115ResidualHandoffTests(unittest.TestCase):
    def test_dynamic_screen_and_confirmation(self) -> None:
        layers = [28, 44, 63]
        specs = condition_specs(
            np.arange(2, 514, dtype=np.int64),
            578,
            layers=layers,
            include_middle_controls=False,
        )
        harms = {
            "l28_video_all": 9,
            "l28_post_video_text": 1,
            "l44_video_all": 4,
            "l44_post_video_text": 4,
            "l63_video_all": 0,
            "l63_post_video_text": 8,
        }
        for split, start in [("screen", 0), ("confirmation", 24)]:
            rows = []
            for offset in range(24):
                transient = offset >= 10
                for spec in specs:
                    condition = spec["condition"]
                    patched = offset >= harms.get(condition, 0)
                    if condition.endswith("full_sequence"):
                        patched = transient
                    correct = ["red", "orange", "yellow"][offset % 3]
                    wrong = ["blue", "green", "purple"][offset % 3]
                    rows.append(
                        {
                            "group_id": f"binding_{start + offset:04d}",
                            "condition": condition,
                            "num_positions": len(spec["positions"]),
                            "baseline_correct": True,
                            "transient_reference_correct": transient,
                            "baseline_parsed": correct,
                            "transient_reference_parsed": correct if transient else wrong,
                            "patched_correct": patched,
                            "patched_parsed": correct if patched else wrong,
                            "matches_transient_reference": condition.endswith("full_sequence"),
                            "hook_patches": 1,
                        }
                    )
            result = analyze(
                {
                    "surface": "decoder_layer_input_residual",
                    "num_groups": 24,
                    "num_completed_groups": 24,
                    "layers": layers,
                    "core_only": True,
                    "failures": [],
                    "rows": rows,
                },
                layers,
                split,
                seed=1,
                resamples=2000,
            )
            self.assertTrue(result["screen_gate"])
            self.assertTrue(result["confirmatory_endpoints"]["all_confirmatory"])


if __name__ == "__main__":
    unittest.main()
