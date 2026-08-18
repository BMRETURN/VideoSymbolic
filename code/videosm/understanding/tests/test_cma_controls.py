#!/usr/bin/env python3
"""Tests for deterministic donor-control assignment."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from probe_cma_controls import donor_assignments, parse_heads


class CmaControlTests(unittest.TestCase):
    def test_head_parser(self) -> None:
        self.assertEqual(parse_heads("19:23,19:0"), [(19, 23), (19, 0)])

    def test_donors_are_distinct_and_label_controlled(self) -> None:
        groups = []
        for index in range(8):
            base = "left" if index % 2 == 0 else "right"
            star = "right" if base == "left" else "left"
            groups.append(
                {
                    "group_id": f"g{index}",
                    "a1_selection": base,
                    "a1_star_selection": star,
                }
            )
        assignment = donor_assignments(groups)
        lookup = {row["group_id"]: row for row in groups}
        for group in groups:
            current = group["group_id"]
            same = assignment[current]["same"]
            opposite = assignment[current]["opposite"]
            self.assertNotEqual(same["group_id"], current)
            self.assertNotEqual(opposite["group_id"], current)
            self.assertEqual(same["a1_star_selection"], group["a1_star_selection"])
            self.assertEqual(opposite["a1_star_selection"], group["a1_selection"])
            self.assertIn(same["group_id"], lookup)


if __name__ == "__main__":
    unittest.main()
