from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h54_qwen3_8b_relative_handoff import analyze
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS
from video_runner import MODEL_SPECS


class H54Qwen3EightBRelativeHandoffTests(unittest.TestCase):
    def test_runner_exposes_8b_checkpoints(self) -> None:
        self.assertEqual(MODEL_SPECS["qwen3_vl_8b_instruct"].checkpoint_name, "Qwen3-VL-8B-Instruct")
        self.assertEqual(MODEL_SPECS["qwen3_vl_8b_thinking"].checkpoint_name, "Qwen3-VL-8B-Thinking")

    def test_positive_relative_transfer_passes(self) -> None:
        strata = [(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS]
        baseline_rows = []
        reference_rows = []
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
            reference_rows.append(
                {
                    **common,
                    "original_parsed": "Yes",
                    "reversed_parsed": "No" if index % 10 < 3 else "Yes",
                    "reversal_sensitive": index % 10 < 3,
                }
            )
            if not sensitive:
                continue
            partial_mode = sensitive_offset % 4
            sensitive_offset += 1
            for layer in (3, 22, 25, 27):
                regions = (
                    ("video_and_downstream",)
                    if layer == 3
                    else ("video_all", "post_video_text", "video_and_downstream")
                )
                for region in regions:
                    if region == "video_and_downstream":
                        matches = True
                    elif layer == 22:
                        matches = region == "video_all"
                    elif layer == 27:
                        matches = region == "post_video_text"
                    elif region == "video_all":
                        matches = partial_mode == 0
                    else:
                        matches = partial_mode in (1, 2)
                    rows.append(
                        {
                            "qa_id": qa_id,
                            "condition": f"l{layer}_{region}",
                            "matches_original_reference": matches,
                            "patched_parsed": "Yes" if matches else "No",
                            "hook_patches": 1,
                            "layout_equal": True,
                            "shape_equal": True,
                        }
                    )
        probe = {
            "profile": "h54_qwen3_8b_relative_handoff",
            "model": "qwen3_vl_8b_instruct",
            "num_groups": 100,
            "num_completed_groups": 100,
            "num_unique_videos": 100,
            "layers": [3, 22, 25, 27],
            "mechanism_layers": [22, 25, 27],
            "relative_depth_mapping": {"22": 40, "25": 44, "27": 48},
            "failures": [],
            "baseline_rows": baseline_rows,
            "rows": rows,
        }
        result = analyze(probe, {"baseline_rows": reference_rows}, seed=7, resamples=2_000)
        self.assertTrue(result["execution_gates"]["all_execution_gates"])
        self.assertTrue(result["handoff_endpoints"]["all_confirmatory"])
        self.assertTrue(result["coherence_endpoints"]["all_confirmatory"])
        self.assertEqual(result["coherence"]["num_incompatible_resolved"], 5)


if __name__ == "__main__":
    unittest.main()
