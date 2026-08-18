#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h113_distributed_necessity import analyze
from probe_generation_necessity import CONDITIONS_H113


class H113AnalysisTests(unittest.TestCase):
    def test_synthetic_distributed_necessity(self) -> None:
        damages = {
            "l19_pair": 0,
            "l19_scanned8": 7,
            "l19_random8": 1,
            "l19_full32": 12,
            "l18_full32": 2,
            "l20_full32": 2,
        }
        rows = []
        for index in range(48):
            baseline = index < 45
            for condition in CONDITIONS_H113:
                patched = baseline and index >= damages[condition]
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
                "condition_profile": "h113",
                "num_groups": 48,
                "num_completed_groups": 48,
                "failures": [],
                "rows": rows,
            },
            seed=1,
            resamples=2000,
        )
        self.assertTrue(result["endpoints"]["full_l19_necessity"])
        self.assertTrue(result["endpoints"]["distributed_over_pair"])
        self.assertTrue(result["endpoints"]["layer_specificity"])
        self.assertTrue(result["endpoints"]["discovery_set_specificity"])


if __name__ == "__main__":
    unittest.main()
