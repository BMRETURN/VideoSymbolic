#!/usr/bin/env python3
"""Probe Qwen2.5-VL-7B handoff on independent H5.1 videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from probe_h56_qwen3_8b_independent_handoff import run_probe
from video_runner import VideoModelRunner


LAYERS = [0, 12, 15, 18]
MECHANISM_LAYERS = [12, 15, 18]
N = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--h51-reference-input", type=Path, required=True)
    parser.add_argument("--discovery-selection-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_input.read_text(encoding="utf-8"))["rows"]
    reference = json.loads(args.h51_reference_input.read_text(encoding="utf-8"))
    discovery = json.loads(args.discovery_selection_input.read_text(encoding="utf-8"))["rows"]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard configuration")
    allowed_qa_ids = {
        str(row["qa_id"])
        for index, row in enumerate(selection)
        if index % args.num_shards == args.shard_index
    }
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if runner.num_layers != 28 or max(LAYERS) >= runner.num_layers:
            raise ValueError(f"H5.10 expected 28 layers, got {runner.num_layers}")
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
            profile="h510_qwen25_7b_independent_handoff",
            model_name="qwen2_5_vl",
            reachability_layer=0,
            allowed_qa_ids=allowed_qa_ids,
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
