#!/usr/bin/env python3

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from probe_generation_rescue import align_groups, condition_specs, donor_assignments


class GenerationRescueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = []
        colors = ["red", "blue", "green", "purple", "orange", "yellow"]
        for index in range(12):
            self.groups.append(
                {
                    "group_id": f"g{index:02d}",
                    "a1_selection": "left" if index % 2 == 0 else "right",
                    "a1_feature": colors[index % len(colors)],
                    "prompt_feature": "prompt",
                    "clean_video": f"v{index}",
                }
            )

    def test_alignment_rejects_latent_mismatch(self) -> None:
        persistent = [dict(row) for row in self.groups]
        pairs = align_groups(self.groups, persistent)
        self.assertEqual(len(pairs), 12)
        persistent[0]["a1_feature"] = "wrong"
        with self.assertRaises(ValueError):
            align_groups(self.groups, persistent)

    def test_donor_assignments_are_semantic_and_nonself(self) -> None:
        assignments = donor_assignments(self.groups)
        lookup = {row["group_id"]: row for row in self.groups}
        for row in self.groups:
            group_id = row["group_id"]
            same = lookup[assignments[group_id]["same"]]
            opposite = lookup[assignments[group_id]["opposite"]]
            self.assertNotEqual(same["group_id"], group_id)
            self.assertNotEqual(opposite["group_id"], group_id)
            self.assertEqual(same["a1_selection"], row["a1_selection"])
            self.assertNotEqual(opposite["a1_selection"], row["a1_selection"])

    def test_conditions_are_frozen(self) -> None:
        assignments = donor_assignments(self.groups)
        specs = condition_specs(assignments, "g00")
        self.assertEqual(len(specs), 11)
        self.assertEqual(sum(spec["condition"] == "candidate_matched_a1" for spec in specs), 1)
        self.assertEqual(sum(spec["alpha"] == 1.0 for spec in specs), 9)

        h110 = condition_specs(assignments, "g00", "h110")
        self.assertEqual(len(h110), 10)
        self.assertEqual(sum(spec["alpha"] == 4.0 for spec in h110), 9)
        self.assertEqual(sum(spec["condition"] == "candidate_matched_a4" for spec in h110), 1)

        h111 = condition_specs(assignments, "g00", "h111")
        self.assertEqual(len(h111), 4)
        self.assertEqual(sum(spec["head"] == (19, 15) for spec in h111), 4)


if __name__ == "__main__":
    unittest.main()
