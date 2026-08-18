#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h116_boundary_scan import analyze
from probe_residual_token_locus import condition_specs


def result_for(layers: list[int], harms: dict[tuple[int, str], int]) -> dict:
    specs = condition_specs(
        np.arange(2, 394, dtype=np.int64),
        500,
        layers=layers,
        include_middle_controls=False,
    )
    rows = []
    for offset in range(24):
        transient = offset >= 12
        for spec in specs:
            region = spec["condition"].split("_", 1)[1]
            patched = offset >= harms.get((spec["layer"], region), 0)
            if region == "full_sequence":
                patched = transient
            correct = ["red", "orange", "yellow"][offset % 3]
            wrong = ["blue", "green", "purple"][offset % 3]
            rows.append(
                {
                    "group_id": f"binding_{offset:04d}",
                    "condition": spec["condition"],
                    "layer": spec["layer"],
                    "baseline_correct": True,
                    "transient_reference_correct": transient,
                    "baseline_parsed": correct,
                    "transient_reference_parsed": correct if transient else wrong,
                    "patched_correct": patched,
                    "patched_parsed": correct if patched else wrong,
                    "matches_transient_reference": region == "full_sequence",
                    "hook_patches": 1,
                }
            )
    return {
        "surface": "decoder_layer_input_residual",
        "num_groups": 24,
        "num_completed_groups": 24,
        "layers": layers,
        "core_only": True,
        "failures": [],
        "rows": rows,
    }


class H116BoundaryScanTests(unittest.TestCase):
    def test_monotonic_boundary(self) -> None:
        anchor = result_for(
            [28, 44, 63],
            {(44, "video_all"): 12, (63, "post_video_text"): 12},
        )
        scan = result_for(
            [48, 52, 56, 60],
            {
                (48, "video_all"): 12,
                (52, "video_all"): 9,
                (52, "post_video_text"): 3,
                (56, "video_all"): 3,
                (56, "post_video_text"): 9,
                (60, "post_video_text"): 12,
            },
        )
        result = analyze(anchor, scan, seed=1, resamples=2000)
        self.assertTrue(result["full_sequence_reachability"])
        self.assertTrue(result["monotonicity"]["both"])
        self.assertEqual(result["candidate_boundary"]["interval"], "(L52, L56]")
        self.assertGreater(result["candidate_boundary"]["dominance_change"]["ci_low"], 0)


if __name__ == "__main__":
    unittest.main()
