from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h57_qwen3_2b_depth_scan import analyze
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS
from probe_h57_qwen3_2b_depth_scan import LAYERS


class H57Qwen3TwoBDepthScanTests(unittest.TestCase):
    def test_positive_discovery_selects_boundary_and_coherence(self) -> None:
        strata = [(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS]
        baseline_rows = []
        reference_8b = []
        reference_32b = []
        rows = []
        sensitive_offset = 0
        for index in range(100):
            question_type, dimension = strata[index // 10]
            qa_id = f"q{index:03d}"
            sensitive = index % 10 < 2
            common = {
                "qa_id": qa_id,
                "relative_video_path": f"videos/{qa_id}.mp4",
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
            for target, threshold in [(reference_8b, 3), (reference_32b, 4)]:
                target.append(
                    {
                        **common,
                        "original_parsed": "Yes",
                        "reversed_parsed": "No" if index % 10 < threshold else "Yes",
                        "reversal_sensitive": index % 10 < threshold,
                    }
                )
            if not sensitive:
                continue
            partial_mode = sensitive_offset % 4
            sensitive_offset += 1
            for layer in LAYERS:
                for region in ("video_all", "post_video_text", "video_and_downstream"):
                    if region == "video_and_downstream":
                        matches = True
                    elif layer <= 9:
                        matches = region == "video_all"
                    elif layer >= 15:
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
            "profile": "h57_qwen3_2b_depth_scan",
            "model": "qwen3_vl_2b_instruct",
            "num_groups": 100,
            "num_completed_groups": 100,
            "num_unique_videos": 100,
            "layers": LAYERS,
            "surface": "decoder_layer_input_residual",
            "alpha": 1.0,
            "failures": [],
            "baseline_rows": baseline_rows,
            "rows": rows,
        }
        result = analyze(
            probe,
            {"baseline_rows": reference_32b},
            {"baseline_rows": reference_8b},
            seed=10,
            resamples=2_000,
        )
        self.assertTrue(result["integrity_gates"]["all_gates"])
        self.assertEqual(result["selected_boundary"]["interval"], "(L9, L12]")
        self.assertEqual(result["selected_boundary"]["strength"], "strong")
        self.assertEqual(result["selected_coherence_zone"]["layer"], 12)
        self.assertEqual(result["selected_coherence_zone"]["incompatible"]["n"], 5)
        self.assertTrue(result["scale_direction_audit"]["directional_prediction_consistent"])


if __name__ == "__main__":
    unittest.main()
