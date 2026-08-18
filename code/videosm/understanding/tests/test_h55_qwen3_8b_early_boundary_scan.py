from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h55_qwen3_8b_early_boundary_scan import analyze


class H55Qwen3EightBEarlyBoundaryTests(unittest.TestCase):
    def test_boundary_and_coherence_selection(self) -> None:
        qa_ids = [f"q{index:02d}" for index in range(23)]
        layers = [4, 7, 10, 13, 16, 19]
        all_layers = [*layers, 22]
        video_counts = {4: 23, 7: 22, 10: 15, 13: 4, 16: 2, 19: 2, 22: 2}
        text_counts = {4: 0, 7: 1, 10: 3, 13: 19, 16: 22, 19: 23, 22: 23}
        scan_rows = []
        anchor_rows = []
        baseline_rows = []
        for index, qa_id in enumerate(qa_ids):
            baseline_rows.append(
                {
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
                    "reversal_sensitive": True,
                }
            )
            for layer in all_layers:
                target = anchor_rows if layer == 22 else scan_rows
                for region in ("video_all", "post_video_text", "video_and_downstream"):
                    if region == "video_and_downstream":
                        matches = True
                    elif region == "video_all":
                        matches = index < video_counts[layer]
                    else:
                        matches = index >= 23 - text_counts[layer]
                    target.append(
                        {
                            "qa_id": qa_id,
                            "condition": f"l{layer}_{region}",
                            "matches_original_reference": matches,
                            "patched_parsed": "Yes" if matches else "No",
                            "hook_patches": 1,
                            "layout_equal": True,
                            "shape_equal": True,
                            "relative_video_path": f"videos/{qa_id}.mp4",
                            "question_type": "binary" if index % 2 == 0 else "mc",
                            "dimension": f"dimension_{index % 5}",
                            "expected_answer": "Yes",
                            "answer_space": ["Yes", "No"],
                            "prompt": f"question {qa_id}",
                            "sampled_frame_hash": f"hash-{qa_id}",
                            "original_parsed": "Yes",
                            "reversed_parsed": "No",
                        }
                    )
        scan = {
            "profile": "h55_qwen3_8b_early_boundary_scan",
            "num_groups": 23,
            "num_completed_groups": 23,
            "qa_ids": qa_ids,
            "layers": layers,
            "anchor_layer": 22,
            "failures": [],
            "rows": scan_rows,
        }
        reference = {"baseline_rows": baseline_rows, "rows": anchor_rows}
        result = analyze(scan, reference, seed=8, resamples=2_000)
        self.assertTrue(result["integrity_gates"]["all_gates"])
        self.assertEqual(result["selected_boundary"]["interval"], "(L10, L13]")
        self.assertEqual(result["selected_boundary"]["strength"], "strong")
        self.assertEqual(result["selected_coherence_zone"]["layer"], 10)


if __name__ == "__main__":
    unittest.main()
