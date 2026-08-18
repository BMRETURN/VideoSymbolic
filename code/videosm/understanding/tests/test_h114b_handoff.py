#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h114b_handoff import analyze
from probe_residual_token_locus import condition_specs


class H114bHandoffTests(unittest.TestCase):
    def test_synthetic_crossover_confirmation(self) -> None:
        import numpy as np

        specs = condition_specs(np.arange(2, 514, dtype=np.int64), 578)
        damages = {
            "l12_video_all": 8,
            "l12_post_video_text": 1,
            "l19_video_all": 4,
            "l19_post_video_text": 4,
            "l27_video_all": 0,
            "l27_post_video_text": 7,
        }
        rows = []
        for offset in range(24):
            group_id = f"binding_{offset + 24:04d}"
            baseline = True
            transient = offset >= 8
            for spec in specs:
                condition = spec["condition"]
                damage = damages.get(condition, 0)
                patched = baseline and offset >= damage
                if condition.endswith("full_sequence"):
                    patched = transient
                correct_word = ["red", "orange", "yellow"][offset % 3]
                wrong_word = ["blue", "green", "purple"][offset % 3]
                parsed = correct_word if patched else wrong_word
                rows.append(
                    {
                        "group_id": group_id,
                        "condition": condition,
                        "baseline_correct": baseline,
                        "transient_reference_correct": transient,
                        "baseline_parsed": correct_word,
                        "transient_reference_parsed": correct_word if transient else wrong_word,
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
            },
            seed=1,
            resamples=2000,
        )
        self.assertTrue(result["endpoints"]["l12_video_dominance"])
        self.assertTrue(result["endpoints"]["l27_text_dominance"])
        self.assertTrue(result["endpoints"]["video_to_text_crossover"])
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertTrue(result["ordered_transition"]["both_orders"])


if __name__ == "__main__":
    unittest.main()
