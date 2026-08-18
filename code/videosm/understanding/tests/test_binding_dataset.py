from __future__ import annotations

import sys
import tempfile
import unittest
import random
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).resolve().parent
MODULE_DIR = HERE.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from data_binding_controlled import (
    _ordered_color_schedule,
    _prompts,
    generate_temporal_binding_dataset,
)
from eval_tasks import parse_answer_by_space
from probe_cma_video import _index_subset, _load_ckpt, _save_ckpt
from video_runner import _fetch_videos_pyav


def _decode(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


class TemporalBindingDatasetTest(unittest.TestCase):
    def test_ordered_color_schedule_balances_every_direction(self) -> None:
        colors = ["red", "blue", "green"]
        schedule = _ordered_color_schedule(colors, 12, random.Random(7))
        counts = {pair: schedule.count(pair) for pair in set(schedule)}
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {2})
        self.assertTrue(all(target != other for target, other in schedule))

        with self.assertRaisesRegex(ValueError, "multiple of 6"):
            _ordered_color_schedule(colors, 10, random.Random(7))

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

    def test_cma_checkpoint_preserves_per_group_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cma.json"
            score_sum = np.zeros((2, 2), dtype=np.float64)
            score_cnt = np.ones((2, 2), dtype=np.int32)
            group_scores = [
                {
                    "group_id": "g0",
                    "scores": [{"layer": 0, "head": 0, "score": 0.1}],
                }
            ]
            _save_ckpt(
                path,
                "feature_retrieval",
                [0, 1],
                [0, 1],
                score_sum,
                score_cnt,
                [],
                group_scores,
                1,
                2,
            )
            loaded = _load_ckpt(path, "feature_retrieval", [0, 1], [0, 1], 2, 2, 2)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["group_scores"], group_scores)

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

            sampled, metadata = _fetch_videos_pyav(
                str(videos / "binding_0000_clean.mp4"),
                sample_indices_fn=lambda metadata, **_: np.array(
                    [0, metadata.total_num_frames - 1], dtype=int
                ),
            )
            self.assertEqual(sampled.shape[0], 2)
            self.assertEqual(len(metadata.frames_indices), 2)


if __name__ == "__main__":
    unittest.main()
