from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h52_narrativetrack_boundary_scan import analyze
from probe_h52_narrativetrack_boundary_scan import JOINT_LAYERS, LAYERS, condition_specs


class H52NarrativeTrackBoundaryScanTests(unittest.TestCase):
    def test_condition_grid(self) -> None:
        specs = condition_specs(np.arange(10, 30, dtype=np.int64), 40)
        self.assertEqual(len(specs), len(LAYERS) * 2 + len(JOINT_LAYERS))
        self.assertEqual(
            {spec["condition"] for spec in specs if "video_and_downstream" in spec["condition"]},
            {"l0_video_and_downstream", "l44_video_and_downstream"},
        )

    def test_strong_boundary_rule_uses_l12_to_l16(self) -> None:
        qa_ids = [f"q{index:02d}" for index in range(27)]
        scan_rows = []
        reference_rows = []
        video_counts = {0: 27, 4: 26, 8: 24, 12: 23, 16: 5, 24: 3, 32: 3, 40: 3, 44: 3, 48: 3}
        text_counts = {0: 1, 4: 2, 8: 3, 12: 4, 16: 22, 24: 24, 32: 24, 40: 24, 44: 24, 48: 23}
        for index, qa_id in enumerate(qa_ids):
            common = {
                "qa_id": qa_id,
                "relative_video_path": f"videos/{qa_id}.mp4",
                "question_type": "binary" if index % 2 == 0 else "mc",
                "dimension": f"dimension_{index % 5}",
                "expected_answer": "Yes",
                "answer_space": ["Yes", "No"],
                "prompt": f"question {qa_id}",
                "sampled_frame_hash": f"hash-{qa_id}",
                "original_parsed": "Yes",
                "reversed_parsed": "No",
                "patched_parsed": "Yes",
                "original_correct": index % 2 == 0,
                "reversal_sensitive": True,
                "hook_patches": 1,
                "layout_equal": True,
                "shape_equal": True,
            }
            for layer in LAYERS:
                for region, counts in (("video_all", video_counts), ("post_video_text", text_counts)):
                    matches = index < counts[layer]
                    scan_rows.append(
                        {
                            **common,
                            "condition": f"l{layer}_{region}",
                            "layer": layer,
                            "matches_original_reference": matches,
                            "patched_parsed": "Yes" if matches else "No",
                        }
                    )
                if layer in JOINT_LAYERS:
                    scan_rows.append(
                        {
                            **common,
                            "condition": f"l{layer}_video_and_downstream",
                            "layer": layer,
                            "matches_original_reference": True,
                        }
                    )
            for region, counts in (("video_all", video_counts), ("post_video_text", text_counts)):
                matches = index < counts[48]
                reference_rows.append(
                    {
                        **common,
                        "condition": f"l48_{region}",
                        "layer": 48,
                        "matches_original_reference": matches,
                        "patched_parsed": "Yes" if matches else "No",
                    }
                )
        scan = {
            "profile": "h52_narrativetrack_boundary_scan",
            "num_groups": 27,
            "num_completed_groups": 27,
            "qa_ids": qa_ids,
            "layers": LAYERS,
            "joint_layers": JOINT_LAYERS,
            "surface": "decoder_layer_input_residual",
            "alpha": 1.0,
            "failures": [],
            "rows": scan_rows,
        }
        reference = {
            "profile": "h51_narrativetrack_real_handoff",
            "failures": [],
            "rows": reference_rows,
        }
        result = analyze(scan, reference, seed=2, resamples=2_000)
        self.assertTrue(result["integrity_gates"]["all_gates"])
        self.assertEqual(result["selected_boundary"]["interval"], "(L12, L16]")
        self.assertEqual(result["selected_boundary"]["strength"], "strong")
        self.assertTrue(result["selection_actionable_for_confirmation"])
        self.assertEqual(result["claim_status"], "discovery_only_requires_new_video_confirmation")


if __name__ == "__main__":
    unittest.main()
