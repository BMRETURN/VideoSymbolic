#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h116b_boundary_confirmation import analyze
from probe_residual_token_locus import condition_specs


def behavior_arm(persistent: bool) -> list[dict]:
    rows = []
    for index in range(48):
        expected = "red" if index % 2 == 0 else "blue"
        limit = 48 if persistent else 12
        rows.append(
            {
                "group_id": f"binding_{index:04d}",
                "task_type": "attribute_tracking",
                "expected_answer": expected,
                "parsed_answer": expected if index < limit else "green",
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


class H116bBoundaryConfirmationTests(unittest.TestCase):
    def test_all_endpoints(self) -> None:
        specs = condition_specs(
            np.arange(2, 394, dtype=np.int64),
            500,
            layers=[48, 52],
            include_middle_controls=False,
        )
        rows = []
        for index in range(48):
            transient = index < 12
            for spec in specs:
                condition = spec["condition"]
                if condition == "l48_video_all" or condition == "l52_post_video_text":
                    patched = transient
                    agreement = True
                elif condition.endswith("full_sequence"):
                    patched = transient
                    agreement = True
                else:
                    patched = True
                    agreement = transient
                correct = ["red", "orange", "yellow"][index % 3]
                wrong = ["blue", "green", "purple"][index % 3]
                rows.append(
                    {
                        "group_id": f"binding_{index:04d}",
                        "condition": condition,
                        "layer": spec["layer"],
                        "baseline_correct": True,
                        "transient_reference_correct": transient,
                        "baseline_parsed": correct,
                        "transient_reference_parsed": correct if transient else wrong,
                        "patched_correct": patched,
                        "patched_parsed": correct if patched else wrong,
                        "matches_transient_reference": agreement,
                        "hook_patches": 1,
                    }
                )
        residual = {
            "surface": "decoder_layer_input_residual",
            "num_groups": 48,
            "num_completed_groups": 48,
            "layers": [48, 52],
            "core_only": True,
            "failures": [],
            "rows": rows,
        }
        result = analyze(
            behavior_arm(False), behavior_arm(True), residual, seed=1, resamples=2000
        )
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertGreater(result["contrasts"]["l48_to_l52_dominance_switch"]["ci_low"], 0)


if __name__ == "__main__":
    unittest.main()
