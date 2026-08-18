from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_h53_independent_handoff_coherence import analyze
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS
from probe_h53_independent_handoff_coherence import (
    condition_specs,
    select_unique_stratified_excluding,
)


class H53IndependentHandoffCoherenceTests(unittest.TestCase):
    def test_selection_excludes_prior_videos(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = []
            excluded = set()
            index = 0
            for question_type in FORMATS:
                for dimension in DIMENSIONS:
                    for local in range(15):
                        video = f"videos/v{index:04d}.mp4"
                        path = root / video
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.touch()
                        if local < 2:
                            excluded.add(video)
                        rows.append(
                            {
                                "id": str(index),
                                "video_path": video,
                                "question_type": question_type,
                                "dimension": dimension,
                            }
                        )
                        index += 1
            selected = select_unique_stratified_excluding(rows, root, excluded, 24)
            self.assertEqual(len(selected), 100)
            self.assertFalse({row["video_path"] for row in selected} & excluded)

    def test_condition_grid_has_architecture_control(self) -> None:
        import numpy as np

        specs = condition_specs(np.arange(10, 30, dtype=np.int64), 40)
        self.assertEqual(len(specs), 10)
        self.assertEqual(specs[0]["condition"], "l3_video_and_downstream")

    def test_positive_handoff_and_coherence_pass(self) -> None:
        strata = [(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS]
        baseline_rows = []
        rows = []
        sensitive_offset = 0
        for index in range(100):
            question_type, dimension = strata[index // 10]
            qa_id = f"q{index:03d}"
            sensitive = index % 10 < 3
            baseline_rows.append(
                {
                    "qa_id": qa_id,
                    "relative_video_path": f"videos/{qa_id}.mp4",
                    "question_type": question_type,
                    "dimension": dimension,
                    "original_parsed": "Yes",
                    "reversed_parsed": "No" if sensitive else "Yes",
                    "reversal_sensitive": sensitive,
                    "original_correct": index % 2 == 0,
                    "reversed_correct_on_original_label": index % 3 == 0,
                    "layout_equal": True,
                    "shape_equal": True,
                }
            )
            if not sensitive:
                continue
            partial_mode = sensitive_offset % 3
            sensitive_offset += 1
            for layer in (3, 40, 44, 48):
                regions = (
                    ("video_and_downstream",)
                    if layer == 3
                    else ("video_all", "post_video_text", "video_and_downstream")
                )
                for region in regions:
                    if region == "video_and_downstream":
                        matches = True
                    elif layer == 40:
                        matches = region == "video_all"
                    elif layer == 48:
                        matches = region == "post_video_text"
                    elif region == "video_all":
                        matches = partial_mode == 0
                    else:
                        matches = partial_mode == 1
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
            "profile": "h53_independent_handoff_coherence",
            "num_groups": 100,
            "num_completed_groups": 100,
            "num_unique_videos": 100,
            "num_overlap_excluded": 0,
            "layers": [3, 40, 44, 48],
            "mechanism_layers": [40, 44, 48],
            "surface": "decoder_layer_input_residual",
            "alpha": 1.0,
            "failures": [],
            "baseline_rows": baseline_rows,
            "rows": rows,
        }
        result = analyze(probe, seed=5, resamples=2_000)
        self.assertTrue(result["execution_gates"]["all_execution_gates"])
        self.assertTrue(result["handoff_endpoints"]["all_confirmatory"])
        self.assertTrue(result["secondary_l44_hybrid"])
        self.assertTrue(result["coherence_endpoints"]["all_confirmatory"])
        self.assertEqual(result["coherence"]["num_incompatible_resolved"], 10)


if __name__ == "__main__":
    unittest.main()
