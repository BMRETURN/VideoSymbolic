from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE_DIR = HERE.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from analyze_h51_narrativetrack_handoff import analyze
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS, select_unique_stratified


class H51NarrativeTrackHandoffTest(unittest.TestCase):
    def test_unique_stratified_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = []
            index = 0
            for question_type in FORMATS:
                for dimension in DIMENSIONS:
                    for _ in range(12):
                        video = f"videos/v{index:04d}.mp4"
                        path = root / video
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                        rows.append(
                            {
                                "id": str(index),
                                "video_path": video,
                                "question_type": question_type,
                                "dimension": dimension,
                            }
                        )
                        index += 1
            selected = select_unique_stratified(rows, root, 20)
            self.assertEqual(len(selected), 100)
            self.assertEqual(len({row["video_path"] for row in selected}), 100)

    def test_positive_handoff_passes(self) -> None:
        strata = [(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS]
        rows = []
        for index in range(100):
            question_type, dimension = strata[index // 10]
            sensitive = index % 10 < 3
            qa_id = f"q{index:03d}"
            for layer in (48, 52):
                for region in ("video_all", "post_video_text", "video_and_downstream"):
                    if region == "video_and_downstream":
                        matches = True
                    elif layer == 48:
                        matches = region == "video_all"
                    else:
                        matches = region == "post_video_text"
                    rows.append(
                        {
                            "qa_id": qa_id,
                            "condition": f"l{layer}_{region}",
                            "hook_patches": 1,
                            "question_type": question_type,
                            "dimension": dimension,
                            "layout_equal": True,
                            "prefix_max_abs_diff": 0.0,
                            "prefix_positions": 10,
                            "joint_positions": 90,
                            "sequence_length": 100,
                            "original_parsed": "Yes",
                            "reversed_parsed": "No" if sensitive else "Yes",
                            "reversal_sensitive": sensitive,
                            "original_correct": index % 2 == 0,
                            "reversed_correct_on_original_label": index % 3 == 0,
                            "matches_original_reference": matches,
                            "patched_parsed": "Yes" if matches else "No",
                        }
                    )
        probe = {
            "profile": "h51_narrativetrack_real_handoff",
            "num_groups": 100,
            "num_completed_groups": 100,
            "num_unique_videos": 100,
            "layers": [48, 52],
            "alpha": 1.0,
            "failures": [],
            "rows": rows,
        }
        result = analyze(probe, 21, 10_000)
        self.assertTrue(result["execution_gates"]["all_execution_gates"])
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertEqual(result["reversal_sensitive"]["n"], 30)
        self.assertIn("answer_instability_rate", result["behavior"])
        self.assertIn("joint_minus_best_partial", result["exploratory_l48_coherence"])


if __name__ == "__main__":
    unittest.main()
