#!/usr/bin/env python3
"""Probe the frozen Qwen3-VL-2B handoff on independent H5.1 videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from probe_h56_qwen3_8b_independent_handoff import run_probe
from video_runner import VideoModelRunner


LAYERS = [3, 9, 12, 15]
MECHANISM_LAYERS = [9, 12, 15]
N = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--h51-reference-input", type=Path, required=True)
    parser.add_argument("--discovery-selection-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_2b_instruct")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_input.read_text(encoding="utf-8"))["rows"]
    reference = json.loads(args.h51_reference_input.read_text(encoding="utf-8"))
    discovery = json.loads(args.discovery_selection_input.read_text(encoding="utf-8"))["rows"]
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if runner.num_layers != 28 or max(LAYERS) >= runner.num_layers:
            raise ValueError(f"H5.8 expected 28 layers, got {runner.num_layers}")
        result = run_probe(
            runner,
            selection,
            reference,
            discovery,
            args.data_root,
            args.output_dir,
            args.max_new_tokens,
            layers=LAYERS,
            mechanism_layers=MECHANISM_LAYERS,
            profile="h58_qwen3_2b_independent_handoff",
            model_name="qwen3_vl_2b_instruct",
        )
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in [
                        "num_groups",
                        "num_completed_groups",
                        "num_unique_videos",
                        "num_overlap_with_discovery",
                        "failures",
                    ]
                },
                indent=2,
            )
        )
    finally:
        runner.unload()


if __name__ == "__main__":
    main()
