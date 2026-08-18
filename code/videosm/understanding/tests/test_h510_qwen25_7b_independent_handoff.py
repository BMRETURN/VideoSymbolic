from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h510_qwen25_7b_independent_handoff import analyze
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS


class H510QwenTwentyFiveIndependentHandoffTests(unittest.TestCase):
    def test_positive_cross_generation_confirmation_passes(self) -> None:
        strata = [(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS]
        baseline_rows = []
        reference_qwen3 = []
        reference_32b = []
        rows = []
        sensitive_offset = 0
        for index in range(100):
            question_type, dimension = strata[index // 10]
            qa_id = f"q{index:03d}"
            sensitive = index % 10 < 2
            common = {
                "qa_id": qa_id,
                "relative_video_path": f"confirmation/{qa_id}.mp4",
                "question_type": question_type,
                "dimension": dimension,
                "expected_answer": "Yes",
                "answer_space": ["Yes", "No"],
                "prompt": f"question {qa_id}",
                "sampled_frame_hash": f"hash-{qa_id}",
            }
            baseline_rows.append(
                {
                    **common,
                    "original_parsed": "Yes",
                    "reversed_parsed": "No" if sensitive else "Yes",
                    "reversal_sensitive": sensitive,
                    "original_correct": index % 2 == 0,
                    "reversed_correct_on_original_label": index % 3 == 0,
                    "layout_equal": True,
                    "shape_equal": True,
                }
            )
            reference_qwen3.append(
                {
                    **common,
                    "original_parsed": "Yes",
                    "reversed_parsed": "No" if index % 10 < 3 else "Yes",
                    "reversal_sensitive": index % 10 < 3,
                }
            )
            reference_32b.append(
                {
                    **common,
                    "original_parsed": "Yes",
                    "reversed_parsed": "No" if index % 10 < 4 else "Yes",
                    "reversal_sensitive": index % 10 < 4,
                }
            )
            if not sensitive:
                continue
            partial_mode = sensitive_offset % 4
            sensitive_offset += 1
            for layer in (0, 12, 15, 18):
                regions = (
                    ("video_and_downstream",)
                    if layer == 0
                    else ("video_all", "post_video_text", "video_and_downstream")
                )
                for region in regions:
                    if region == "video_and_downstream":
                        matches = True
                    elif layer == 12:
                        matches = region == "video_all"
                    elif layer == 18:
                        matches = region == "post_video_text"
                    elif region == "video_all":
                        matches = partial_mode == 1
                    else:
                        matches = partial_mode in (2, 3)
                    rows.append(
                        {
                            "qa_id": qa_id,
                            "condition": f"l{layer}_{region}",
                            "layer": layer,
                            "matches_original_reference": matches,
                            "patched_parsed": "Yes" if matches else "No",
                            "hook_patches": 1,
                            "layout_equal": True,
                            "shape_equal": True,
                        }
                    )
        probe = {
            "profile": "h510_qwen25_7b_independent_handoff",
            "model": "qwen2_5_vl",
            "num_groups": 100,
            "num_completed_groups": 100,
            "num_unique_videos": 100,
            "num_overlap_with_discovery": 0,
            "layers": [0, 12, 15, 18],
            "mechanism_layers": [12, 15, 18],
            "surface": "decoder_layer_input_residual",
            "alpha": 1.0,
            "failures": [],
            "baseline_rows": baseline_rows,
            "rows": rows,
        }
        result = analyze(
            probe,
            {"rows": reference_32b},
            {"baseline_rows": reference_qwen3},
            seed=13,
            resamples=2_000,
        )
        self.assertTrue(result["execution_gates"]["all_execution_gates"])
        self.assertTrue(result["handoff_endpoints"]["all_confirmatory"])
        self.assertTrue(result["coherence_endpoints"]["all_confirmatory"])
        self.assertEqual(result["coherence"]["num_incompatible_resolved"], 5)
        self.assertTrue(result["cross_generation"]["endpoints"]["all_confirmatory"])


if __name__ == "__main__":
    unittest.main()
