#!/usr/bin/env python3
"""Scan early residual handoff layers on frozen H5.1-sensitive videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from probe_generation_rescue import write_json
from probe_h51_narrativetrack_handoff import (
    _tensor_equal,
    load_uniform_frames,
    make_frame_inputs,
)
from probe_residual_token_locus import (
    VIDEO_TOKEN_ID,
    capture_residual_inputs,
    generate_with_residual_patch,
)
from video_runner import VideoModelRunner


LAYERS = [0, 4, 8, 12, 16, 24, 32, 40, 44]
JOINT_LAYERS = [0, 44]
N = 27


def condition_specs(video_positions: np.ndarray, sequence_length: int) -> list[dict[str, Any]]:
    if len(video_positions) < 1 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be non-empty and ascending")
    post_video = np.arange(int(video_positions[-1]) + 1, sequence_length, dtype=np.int64)
    joint = np.arange(int(video_positions[0]), sequence_length, dtype=np.int64)
    specs: list[dict[str, Any]] = []
    for layer in LAYERS:
        specs.extend(
            [
                {"condition": f"l{layer}_video_all", "layer": layer, "positions": video_positions},
                {
                    "condition": f"l{layer}_post_video_text",
                    "layer": layer,
                    "positions": post_video,
                },
            ]
        )
        if layer in JOINT_LAYERS:
            specs.append(
                {
                    "condition": f"l{layer}_video_and_downstream",
                    "layer": layer,
                    "positions": joint,
                }
            )
    return specs


def frozen_selection(
    selection: dict[str, Any], h51_analysis: dict[str, Any]
) -> list[dict[str, Any]]:
    sensitive_ids = [str(value) for value in h51_analysis["reversal_sensitive"]["qa_ids"]]
    by_id = {str(row["qa_id"]): row for row in selection["rows"]}
    if len(sensitive_ids) != N or len(set(sensitive_ids)) != N:
        raise ValueError("H5.2 requires exactly 27 unique H5.1-sensitive IDs")
    if any(qa_id not in by_id for qa_id in sensitive_ids):
        raise ValueError("An H5.1-sensitive ID is missing from the frozen selection")
    return [by_id[qa_id] for qa_id in sensitive_ids]


def h51_reference_lookup(reference: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if reference.get("profile") != "h51_narrativetrack_real_handoff":
        raise ValueError("Unexpected H5.1 reference profile")
    rows = {
        str(row["qa_id"]): row
        for row in reference["rows"]
        if row["condition"] == "l48_video_all"
    }
    return rows


def run_probe(
    runner: VideoModelRunner,
    selected: list[dict[str, Any]],
    reference: dict[str, Any],
    data_root: Path,
    output_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    reference_by_id = h51_reference_lookup(reference)
    failures: list[dict[str, str]] = []

    for selection in selected:
        qa_id = str(selection["qa_id"])
        checkpoint = checkpoint_dir / f"{qa_id}.json"
        if checkpoint.exists():
            continue
        try:
            reference_row = reference_by_id[qa_id]
            frozen_keys = [
                "relative_video_path",
                "question_type",
                "dimension",
                "expected_answer",
                "answer_space",
                "prompt",
            ]
            if any(selection[key] != reference_row[key] for key in frozen_keys):
                raise ValueError("Frozen H5.1 metadata do not match the reference run")
            if not reference_row["reversal_sensitive"]:
                raise ValueError("H5.2 received a non-sensitive H5.1 group")

            frames, metadata = load_uniform_frames(data_root / selection["relative_video_path"])
            reversed_frames = frames[::-1].copy()
            if not np.array_equal(frames, reversed_frames[::-1]):
                raise ValueError("Reverse frame multiset audit failed")
            sampled_hash = hashlib.sha256(frames).hexdigest()
            if sampled_hash != reference_row["sampled_frame_hash"]:
                raise ValueError("Decoded frames differ from the H5.1 frozen sample")

            original_inputs = make_frame_inputs(runner, frames, selection["prompt"])
            reversed_inputs = make_frame_inputs(runner, reversed_frames, selection["prompt"])
            layout_keys = ["input_ids", "attention_mask", "video_grid_thw"]
            layout_equal = all(
                _tensor_equal(original_inputs, reversed_inputs, key) for key in layout_keys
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
            specs = condition_specs(video_positions, len(input_ids))
            original_cache = capture_residual_inputs(runner, original_inputs, LAYERS)
            answer_space = list(selection["answer_space"])
            original_parsed = str(reference_row["original_parsed"])
            reversed_parsed = str(reference_row["reversed_parsed"])
            rows = []
            for spec in specs:
                patched_text, hook_patches = generate_with_residual_patch(
                    runner,
                    reversed_inputs,
                    int(spec["layer"]),
                    spec["positions"],
                    original_cache[int(spec["layer"])],
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, answer_space)
                rows.append(
                    {
                        **selection,
                        "condition": spec["condition"],
                        "layer": int(spec["layer"]),
                        "num_positions": int(len(spec["positions"])),
                        "sequence_length": int(len(input_ids)),
                        "num_video_positions": int(len(video_positions)),
                        "layout_equal": layout_equal,
                        "shape_equal": shape_equal,
                        "source_total_frames": int(metadata.total_num_frames),
                        "source_duration": float(metadata.duration),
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
        "profile": "h52_narrativetrack_boundary_scan",
        "num_groups": len(selected),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "qa_ids": [str(row["qa_id"]) for row in selected],
        "layers": LAYERS,
        "joint_layers": JOINT_LAYERS,
        "direction": "reversed_recipient_original_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "sampled_frames": 16,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "boundary_scan_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--reference-input", type=Path, required=True)
    parser.add_argument("--analysis-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_32b_instruct")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_input.read_text(encoding="utf-8"))
    reference = json.loads(args.reference_input.read_text(encoding="utf-8"))
    h51_analysis = json.loads(args.analysis_input.read_text(encoding="utf-8"))
    selected = frozen_selection(selection, h51_analysis)
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if max(LAYERS) >= runner.num_layers:
            raise ValueError(f"{args.model_key} has only {runner.num_layers} layers")
        result = run_probe(
            runner,
            selected,
            reference,
            args.data_root,
            args.output_dir,
            args.max_new_tokens,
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
