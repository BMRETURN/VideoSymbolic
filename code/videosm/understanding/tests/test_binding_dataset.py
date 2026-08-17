from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_DIR = HERE.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data_binding_controlled import _prompts, generate_temporal_binding_dataset
from eval_tasks import parse_answer_by_space
from probe_cma_video import _index_subset


def _decode(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


class TemporalBindingDatasetTest(unittest.TestCase):
    def test_thinking_parser_requires_final_answer(self) -> None:
        choices = ["left", "right"]
        self.assertEqual(parse_answer_by_space("maybe left", choices, True), "")
        self.assertEqual(
            parse_answer_by_space("maybe left\n</think>\nright", choices, True),
            "right",
        )

    def test_index_subset_spans_the_model(self) -> None:
        self.assertEqual(_index_subset(28, 4, 1), [0, 9, 18, 27])
        self.assertEqual(_index_subset(8, 8, 1), list(range(8)))

    def test_neutral_prompt_is_marker_condition_invariant(self) -> None:
        self.assertEqual(_prompts(False, "neutral"), _prompts(True, "neutral"))

    def test_counterfactual_pixel_invariants_and_balance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binding_v2_test_") as temp_dir:
            summary = generate_temporal_binding_dataset(
                Path(temp_dir),
                {
                    "seed": 7,
                    "width": 128,
                    "height": 128,
                    "fps": 4,
                    "num_frames": 12,
                    "num_groups": 2,
                    "marker_frames": 3,
                    "color_reveal_frame": 6,
                    "camera_modes": ["jitter"],
                    "colors": ["red", "blue", "green", "purple"],
                    "motion_templates": ["linear_h", "arc"],
                    "motion_template_weights": [1, 1],
                },
            )
            videos = Path(temp_dir) / "controlled_videos"
            clean = _decode(videos / "binding_0000_clean.mp4")
            swap_id = _decode(videos / "binding_0000_swap_id.mp4")
            swap_feat = _decode(videos / "binding_0000_swap_feat.mp4")

            self.assertTrue(np.array_equal(clean[3:], swap_id[3:]))
            self.assertTrue(np.array_equal(clean[:6], swap_feat[:6]))
            self.assertFalse(np.array_equal(clean[:3], swap_id[:3]))
            self.assertFalse(np.array_equal(clean[6:], swap_feat[6:]))
            self.assertEqual(summary["label_distribution"]["target_id"], {"0": 1, "1": 1})
            self.assertEqual(summary["label_distribution"]["spatial"], {"left": 1, "right": 1})


if __name__ == "__main__":
    unittest.main()
