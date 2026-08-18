from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h52a_deepstack_reachability import analyze


class H52ADeepstackReachabilityTests(unittest.TestCase):
    def test_ordered_recovery_passes(self) -> None:
        qa_ids = [f"q{index:02d}" for index in range(27)]
        counts = {0: 17, 1: 20, 2: 24, 3: 27}
        audit_rows = []
        h52_rows = []
        for index, qa_id in enumerate(qa_ids):
            common = {
                "qa_id": qa_id,
                "relative_video_path": f"videos/{qa_id}.mp4",
                "sampled_frame_hash": f"hash-{qa_id}",
                "original_parsed": "Yes",
                "reversed_parsed": "No",
                "patched_parsed": "Yes",
                "layout_equal": True,
                "shape_equal": True,
                "hook_patches": 1,
            }
            h52_rows.append(
                {
                    **common,
                    "condition": "l0_video_and_downstream",
                    "matches_original_reference": index < counts[0],
                }
            )
            for layer in (1, 2, 3):
                audit_rows.append(
                    {
                        **common,
                        "condition": f"l{layer}_video_and_downstream",
                        "matches_original_reference": index < counts[layer],
                    }
                )
        audit = {
            "profile": "h52a_deepstack_reachability",
            "num_groups": 27,
            "num_completed_groups": 27,
            "qa_ids": qa_ids,
            "layers": [1, 2, 3],
            "reused_layer": 0,
            "failures": [],
            "rows": audit_rows,
        }
        result = analyze(audit, {"rows": h52_rows}, seed=4, resamples=2_000)
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertEqual(
            result["interpretation"], "post_layer_deepstack_reinjection_explains_l0_failure"
        )
        self.assertEqual(
            result["h52_boundary_status_unchanged"],
            "technical_gate_failed_boundary_selection_not_actionable",
        )


if __name__ == "__main__":
    unittest.main()
