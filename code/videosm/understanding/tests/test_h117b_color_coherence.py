from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE_DIR = HERE.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from analyze_h117b_color_coherence import (
    CONDITIONS,
    JOINT,
    PREFIX,
    TEXT,
    VIDEO,
    analyze,
    display_answer,
)


COLORS = ["red", "blue", "green", "purple", "orange", "yellow"]


def _predictions(persistent: bool) -> list[dict[str, object]]:
    rows = []
    for index in range(60):
        expected = COLORS[index % len(COLORS)]
        for task in ("attribute_tracking", "spatial_tracking"):
            if task == "attribute_tracking":
                parsed = expected if persistent or index % 2 == 0 else COLORS[(index + 1) % 6]
            else:
                expected = "left" if index % 2 == 0 else "right"
                parsed = expected
            rows.append(
                {
                    "group_id": f"binding_{index:04d}",
                    "task_type": task,
                    "expected_answer": expected,
                    "parsed_answer": parsed,
                }
            )
    return rows


def _probe(num_incompatible: int) -> dict[str, object]:
    relations = [(target, other) for target in COLORS for other in COLORS if target != other] * 2
    rows = []
    for index, (target, other) in enumerate(relations):
        group_id = f"binding_{index:04d}"
        for condition in CONDITIONS:
            partial_failure = index < num_incompatible and condition in {VIDEO, TEXT}
            rows.append(
                {
                    "group_id": group_id,
                    "condition": condition,
                    "hook_patches": 1,
                    "target_color": target,
                    "distractor_color": other,
                    "color_relation": f"{target}->{other}",
                    "baseline_parsed": target,
                    "transient_reference_parsed": other,
                    "patched_parsed": target if partial_failure else other,
                    "matches_transient_reference": not partial_failure,
                    "matches_persistent_baseline": condition == PREFIX,
                    "off_palette": False,
                    "prefix_max_abs_diff": 0.0,
                }
            )
    return {
        "profile": "h117b_color_balanced_coherence",
        "num_groups": 60,
        "num_completed_groups": 60,
        "layer": 48,
        "alpha": 1.0,
        "failures": [],
        "rows": rows,
    }


class H117bColorCoherenceTest(unittest.TestCase):
    def test_display_answer_preserves_off_palette_text(self) -> None:
        self.assertEqual(
            display_answer({"parsed": "", "text": "gray"}, "parsed", "text"),
            "gray (off-palette)",
        )

    def test_positive_replication_passes_all_endpoints(self) -> None:
        result = analyze(_predictions(False), _predictions(True), _probe(6), 19, 10_000)
        self.assertTrue(result["behavior"]["gates"]["all_behavior_gates"])
        self.assertTrue(result["interpretability_gate"]["passed"])
        self.assertTrue(result["endpoints"]["all_confirmatory"])
        self.assertEqual(result["interpretability_gate"]["num_incompatible"], 6)
        self.assertEqual(result["data_balance"]["num_directed_relations"], 30)

    def test_insufficient_incompatibility_is_inconclusive(self) -> None:
        result = analyze(_predictions(False), _predictions(True), _probe(2), 19, 1_000)
        self.assertFalse(result["interpretability_gate"]["passed"])
        self.assertFalse(result["endpoints"]["all_confirmatory"])


if __name__ == "__main__":
    unittest.main()
