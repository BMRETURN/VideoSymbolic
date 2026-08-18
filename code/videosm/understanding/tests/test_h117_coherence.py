#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h117_coherence import analyze
from probe_h117_coherence import coherence_specs


class H117CoherenceTests(unittest.TestCase):
    def test_partition_and_restoration(self) -> None:
        specs = coherence_specs(np.arange(5, 397, dtype=np.int64), 480)
        self.assertEqual(len(specs[0]["positions"]), 5)
        self.assertEqual(len(specs[1]["positions"]), 475)
        existing_rows = []
        coherence_rows = []
        gray_ids = {f"binding_{index:04d}" for index in range(5)}
        for index in range(48):
            group_id = f"binding_{index:04d}"
            baseline = "yellow" if group_id in gray_ids else "red"
            transient = "orange" if group_id in gray_ids else "blue"
            for condition in ["l48_video_all", "l48_post_video_text", "l48_full_sequence"]:
                if condition == "l48_full_sequence":
                    patched = transient
                elif group_id in gray_ids:
                    patched = "gray"
                else:
                    patched = transient
                existing_rows.append(
                    {
                        "group_id": group_id,
                        "condition": condition,
                        "patched_text": patched,
                        "matches_transient_reference": patched == transient,
                        "hook_patches": 1,
                    }
                )
            for condition, patched in [
                ("l48_pre_video_context", baseline),
                ("l48_video_and_downstream", transient),
            ]:
                coherence_rows.append(
                    {
                        "group_id": group_id,
                        "condition": condition,
                        "num_positions": 5 if condition.endswith("context") else 475,
                        "sequence_length": 480,
                        "pre_video_max_abs_diff": 0.0,
                        "patched_parsed": patched,
                        "matches_transient_reference": patched == transient,
                        "matches_persistent_baseline": patched == baseline,
                        "off_palette": False,
                        "hook_patches": 1,
                    }
                )
        existing = {
            "num_completed_groups": 48,
            "failures": [],
            "rows": existing_rows,
        }
        coherence = {
            "profile": "h117_l48_coherence",
            "num_completed_groups": 48,
            "failures": [],
            "rows": coherence_rows,
        }
        result = analyze(existing, coherence, seed=1, resamples=2000)
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertGreater(result["coherence_restoration_contrast"]["ci_low"], 0)


if __name__ == "__main__":
    unittest.main()
