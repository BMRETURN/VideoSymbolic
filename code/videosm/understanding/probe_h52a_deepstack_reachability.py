#!/usr/bin/env python3
"""Audit joint residual reachability after Qwen3-VL deepstack injections."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from probe_generation_rescue import write_json
from probe_h51_narrativetrack_handoff import _tensor_equal, load_uniform_frames, make_frame_inputs
from probe_h52_narrativetrack_boundary_scan import N, frozen_selection, h51_reference_lookup
from probe_residual_token_locus import (
    VIDEO_TOKEN_ID,
    capture_residual_inputs,
    generate_with_residual_patch,
)
from video_runner import VideoModelRunner


LAYERS = [1, 2, 3]


def run_probe(
    runner: VideoModelRunner,
    selected: list[dict[str, Any]],
    reference: dict[str, Any],
    h52_scan: dict[str, Any],
    data_root: Path,
    output_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reference_by_id = h51_reference_lookup(reference)
    h52_l0 = {
        str(row["qa_id"]): row
        for row in h52_scan["rows"]
        if row["condition"] == "l0_video_and_downstream"
    }
    failures: list[dict[str, str]] = []

    for selection in selected:
        qa_id = str(selection["qa_id"])
        checkpoint = checkpoint_dir / f"{qa_id}.json"
        if checkpoint.exists():
            continue
        try:
            reference_row = reference_by_id[qa_id]
            l0_row = h52_l0[qa_id]
            frames, metadata = load_uniform_frames(data_root / selection["relative_video_path"])
            sampled_hash = hashlib.sha256(frames).hexdigest()
            if sampled_hash != reference_row["sampled_frame_hash"] or sampled_hash != l0_row["sampled_frame_hash"]:
                raise ValueError("Decoded frames differ from H5.1/H5.2")
            original_inputs = make_frame_inputs(runner, frames, selection["prompt"])
            reversed_inputs = make_frame_inputs(runner, frames[::-1].copy(), selection["prompt"])
            layout_equal = all(
                _tensor_equal(original_inputs, reversed_inputs, key)
                for key in ["input_ids", "attention_mask", "video_grid_thw"]
            )
            shape_equal = all(
                key not in original_inputs
                or key not in reversed_inputs
                or tuple(original_inputs[key].shape) == tuple(reversed_inputs[key].shape)
                for key in set(original_inputs) | set(reversed_inputs)
            )
            if not layout_equal or not shape_equal:
                raise ValueError("Original/reversed multimodal layouts differ")
            input_ids = original_inputs["input_ids"][0].detach().cpu().numpy()
            video_positions = np.flatnonzero(input_ids == VIDEO_TOKEN_ID).astype(np.int64)
            joint_positions = np.arange(int(video_positions[0]), len(input_ids), dtype=np.int64)
            original_cache = capture_residual_inputs(runner, original_inputs, LAYERS)
            original_parsed = str(reference_row["original_parsed"])
            reversed_parsed = str(reference_row["reversed_parsed"])
            answer_space = list(selection["answer_space"])
            rows = []
            for layer in LAYERS:
                patched_text, hook_patches = generate_with_residual_patch(
                    runner,
                    reversed_inputs,
                    layer,
                    joint_positions,
                    original_cache[layer],
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, answer_space)
                rows.append(
                    {
                        **selection,
                        "condition": f"l{layer}_video_and_downstream",
                        "layer": layer,
                        "num_positions": int(len(joint_positions)),
                        "sequence_length": int(len(input_ids)),
                        "layout_equal": layout_equal,
                        "shape_equal": shape_equal,
                        "source_total_frames": int(metadata.total_num_frames),
                        "sampled_frame_hash": sampled_hash,
                        "original_parsed": original_parsed,
                        "reversed_parsed": reversed_parsed,
                        "patched_text": patched_text,
                        "patched_parsed": patched_parsed,
                        "matches_original_reference": bool(
                            original_parsed and patched_parsed == original_parsed
                        ),
                        "matches_reversed_baseline": bool(
                            reversed_parsed and patched_parsed == reversed_parsed
                        ),
                        "hook_patches": hook_patches,
                    }
                )
            write_json(checkpoint, {"qa_id": qa_id, "rows": rows})
        except Exception as exc:
            failures.append({"qa_id": qa_id, "error": f"{type(exc).__name__}: {exc}"})

    rows = []
    for checkpoint in sorted(checkpoint_dir.glob("*.json")):
        rows.extend(json.loads(checkpoint.read_text(encoding="utf-8"))["rows"])
    result = {
        "profile": "h52a_deepstack_reachability",
        "num_groups": len(selected),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "qa_ids": [str(row["qa_id"]) for row in selected],
        "layers": LAYERS,
        "reused_layer": 0,
        "direction": "reversed_recipient_original_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "deepstack_reachability_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--reference-input", type=Path, required=True)
    parser.add_argument("--analysis-input", type=Path, required=True)
    parser.add_argument("--h52-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_32b_instruct")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_input.read_text(encoding="utf-8"))
    reference = json.loads(args.reference_input.read_text(encoding="utf-8"))
    analysis = json.loads(args.analysis_input.read_text(encoding="utf-8"))
    h52_scan = json.loads(args.h52_input.read_text(encoding="utf-8"))
    selected = frozen_selection(selection, analysis)
    if len(selected) != N:
        raise ValueError("H5.2a requires the frozen 27 groups")
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        result = run_probe(
            runner, selected, reference, h52_scan, args.data_root, args.output_dir, args.max_new_tokens
        )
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
