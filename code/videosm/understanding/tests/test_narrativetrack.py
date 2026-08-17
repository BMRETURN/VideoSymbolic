#!/usr/bin/env python3
"""Unit tests for the NarrativeTrack adapter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from data_real_narrativetrack import build_narrativetrack_manifest
from eval_tasks import evaluate_real_predictions, parse_answer_by_space


class NarrativeTrackTests(unittest.TestCase):
    def test_answer_parsing(self) -> None:
        self.assertEqual(parse_answer_by_space("Yes", ["Yes", "No"]), "Yes")
        self.assertEqual(parse_answer_by_space("The answer is (c).", ["a", "b", "c", "d"]), "c")
        self.assertEqual(parse_answer_by_space("a,c,b", ["a,b,c", "a,c,b"]), "a,c,b")

    def test_manifest_and_metadata_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "videos" / "clip.mp4"
            video.parent.mkdir(parents=True)
            video.touch()
            rows = [
                {
                    "video_path": "videos/clip.mp4",
                    "entity_id": "entity1",
                    "track_type": "reappear",
                    "question_type": "binary",
                    "dimension": "entity_ambiguity",
                    "distractor_type": "real",
                    "template_type": "start_to_later",
                    "question": "Is this the same person?",
                    "answer": "Yes",
                    "id": 1,
                }
            ]
            (root / "narrativetrack_qa.json").write_text(json.dumps(rows), encoding="utf-8")
            summary = build_narrativetrack_manifest(root / "out", root)
            self.assertEqual(summary["num_samples"], 1)
            manifest_row = json.loads((root / "out" / "real_manifest.jsonl").read_text())
            metrics = evaluate_real_predictions([{**manifest_row, "parsed_answer": "Yes"}])
            self.assertEqual(metrics["by_dimension"]["entity_ambiguity"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
