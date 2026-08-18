#!/usr/bin/env python3
"""Probe L48 coherence on an independent directed-color-balanced dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from probe_generation_rescue import COLORS, align_groups, generate_unpatched, load_jsonl, write_json
from probe_residual_token_locus import (
    VIDEO_TOKEN_ID,
    capture_residual_inputs,
    generate_with_residual_patch,
)
from video_runner import VideoModelRunner


LAYER = 48


def intervention_specs(video_positions: np.ndarray, sequence_length: int) -> list[dict[str, Any]]:
    if len(video_positions) < 1 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be a non-empty ascending span")
    first_video = int(video_positions[0])
    last_video = int(video_positions[-1])
    return [
        {"condition": "l48_video_all", "positions": video_positions},
        {
            "condition": "l48_post_video_text",
            "positions": np.arange(last_video + 1, sequence_length, dtype=np.int64),
        },
        {
            "condition": "l48_pre_video_context",
            "positions": np.arange(first_video, dtype=np.int64),
        },
        {
            "condition": "l48_video_and_downstream",
            "positions": np.arange(first_video, sequence_length, dtype=np.int64),
        },
    ]


def run_probe(
    runner: VideoModelRunner,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    output_dir: Path,
    fps: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    for transient, persistent in pairs:
        group_id = str(transient["group_id"])
        checkpoint = checkpoint_dir / f"{group_id}.json"
        if checkpoint.exists():
            continue
        try:
            transient_inputs = runner.make_inputs(
                str(transient["clean_video"]), str(transient["prompt_feature"]), fps=fps
            )
            persistent_inputs = runner.make_inputs(
                str(persistent["clean_video"]), str(persistent["prompt_feature"]), fps=fps
            )
            transient_ids = transient_inputs["input_ids"][0].detach().cpu().numpy()
            persistent_ids = persistent_inputs["input_ids"][0].detach().cpu().numpy()
            if not np.array_equal(transient_ids, persistent_ids):
                raise ValueError(f"Input IDs are not aligned for {group_id}")
            video_positions = np.flatnonzero(persistent_ids == VIDEO_TOKEN_ID).astype(np.int64)
            specs = intervention_specs(video_positions, len(persistent_ids))
            transient_cache = capture_residual_inputs(runner, transient_inputs, [LAYER])[LAYER]
            persistent_cache = capture_residual_inputs(runner, persistent_inputs, [LAYER])[LAYER]
            prefix_positions = specs[2]["positions"]
            prefix_max_abs_diff = float(
                np.max(
                    np.abs(
                        transient_cache[prefix_positions] - persistent_cache[prefix_positions]
                    )
                )
                if len(prefix_positions)
                else 0.0
            )
            persistent_text = generate_unpatched(runner, persistent_inputs, max_new_tokens)
            transient_text = generate_unpatched(runner, transient_inputs, max_new_tokens)
            persistent_parsed = parse_answer_by_space(persistent_text, COLORS)
            transient_parsed = parse_answer_by_space(transient_text, COLORS)
            target_color = str(persistent["a1_feature"]).lower()
            distractor_color = str(persistent["a1_star_feature"]).lower()
            rows = []
            for spec in specs:
                patched_text, hook_patches = generate_with_residual_patch(
                    runner,
                    persistent_inputs,
                    LAYER,
                    spec["positions"],
                    transient_cache,
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, COLORS)
                rows.append(
                    {
                        "group_id": group_id,
                        "condition": spec["condition"],
                        "layer": LAYER,
                        "num_positions": int(len(spec["positions"])),
                        "sequence_length": int(len(persistent_ids)),
                        "num_video_positions": int(len(video_positions)),
                        "prefix_max_abs_diff": prefix_max_abs_diff,
                        "target_color": target_color,
                        "distractor_color": distractor_color,
                        "color_relation": f"{target_color}->{distractor_color}",
                        "baseline_text": persistent_text,
                        "baseline_parsed": persistent_parsed,
                        "baseline_correct": persistent_parsed == target_color,
                        "transient_reference_text": transient_text,
                        "transient_reference_parsed": transient_parsed,
                        "transient_reference_correct": transient_parsed == target_color,
                        "patched_text": patched_text,
                        "patched_parsed": patched_parsed,
                        "patched_correct": patched_parsed == target_color,
                        "matches_transient_reference": patched_parsed == transient_parsed,
                        "matches_persistent_baseline": patched_parsed == persistent_parsed,
                        "off_palette": not bool(patched_parsed),
                        "hook_patches": hook_patches,
                    }
                )
            write_json(checkpoint, {"group_id": group_id, "rows": rows})
        except Exception as exc:
            failures.append({"group_id": group_id, "error": f"{type(exc).__name__}: {exc}"})

    rows = []
    for checkpoint in sorted(checkpoint_dir.glob("*.json")):
        rows.extend(json.loads(checkpoint.read_text(encoding="utf-8"))["rows"])
    result = {
        "profile": "h117b_color_balanced_coherence",
        "num_groups": len(pairs),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "group_ids": [str(transient["group_id"]) for transient, _ in pairs],
        "direction": "persistent_recipient_transient_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "layer": LAYER,
        "video_token_id": VIDEO_TOKEN_ID,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "color_coherence_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-root", type=Path, required=True)
    parser.add_argument("--persistent-root", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_32b_instruct")
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transient = load_jsonl(
        args.transient_root / "data_controlled" / "controlled_cma_manifest.jsonl"
    )
    persistent = load_jsonl(
        args.persistent_root / "data_controlled" / "controlled_cma_manifest.jsonl"
    )
    pairs = align_groups(transient, persistent)
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if LAYER >= runner.num_layers:
            raise ValueError(f"{args.model_key} has only {runner.num_layers} layers")
        result = run_probe(runner, pairs, args.output_dir, args.fps, args.max_new_tokens)
        print(
            json.dumps(
                {key: result[key] for key in ["num_groups", "num_completed_groups", "failures"]},
                indent=2,
            )
        )
    finally:
        runner.unload()


if __name__ == "__main__":
    main()
