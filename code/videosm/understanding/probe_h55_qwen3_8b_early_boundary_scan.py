#!/usr/bin/env python3
"""Scan early Qwen3-VL-8B residual handoff and coherence layers."""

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
from probe_residual_token_locus import (
    VIDEO_TOKEN_ID,
    capture_residual_inputs,
    generate_with_residual_patch,
)
from video_runner import VideoModelRunner


LAYERS = [4, 7, 10, 13, 16, 19]
ANCHOR_LAYER = 22
N = 23


def condition_specs(video_positions: np.ndarray, sequence_length: int) -> list[dict[str, Any]]:
    if len(video_positions) < 1 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be non-empty and ascending")
    post_video = np.arange(int(video_positions[-1]) + 1, sequence_length, dtype=np.int64)
    joint = np.arange(int(video_positions[0]), sequence_length, dtype=np.int64)
    specs = []
    for layer in LAYERS:
        specs.extend(
            [
                {"condition": f"l{layer}_video_all", "layer": layer, "positions": video_positions},
                {
                    "condition": f"l{layer}_post_video_text",
                    "layer": layer,
                    "positions": post_video,
                },
                {
                    "condition": f"l{layer}_video_and_downstream",
                    "layer": layer,
                    "positions": joint,
                },
            ]
        )
    return specs


def run_probe(
    runner: VideoModelRunner,
    selection_rows: list[dict[str, Any]],
    h54_reference: dict[str, Any],
    data_root: Path,
    output_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    baseline_by_id = {str(row["qa_id"]): row for row in h54_reference["baseline_rows"]}
    sensitive_ids = sorted(
        qa_id for qa_id, row in baseline_by_id.items() if row["reversal_sensitive"]
    )
    if len(sensitive_ids) != N:
        raise ValueError("H5.5 requires the frozen 23 H5.4-sensitive groups")
    selection_by_id = {str(row["qa_id"]): row for row in selection_rows}
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []

    for qa_id in sensitive_ids:
        checkpoint = checkpoint_dir / f"{qa_id}.json"
        if checkpoint.exists():
            continue
        try:
            selection = selection_by_id[qa_id]
            reference = baseline_by_id[qa_id]
            identity_keys = [
                "relative_video_path",
                "question_type",
                "dimension",
                "expected_answer",
                "answer_space",
                "prompt",
            ]
            if any(selection[key] != reference[key] for key in identity_keys):
                raise ValueError("H5.4 stimulus identity mismatch")
            frames, metadata = load_uniform_frames(data_root / selection["relative_video_path"])
            sampled_hash = hashlib.sha256(frames).hexdigest()
            if sampled_hash != reference["sampled_frame_hash"]:
                raise ValueError("Decoded frames differ from H5.4")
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
            original_cache = capture_residual_inputs(runner, original_inputs, LAYERS)
            rows = []
            for spec in condition_specs(video_positions, len(input_ids)):
                patched_text, hook_patches = generate_with_residual_patch(
                    runner,
                    reversed_inputs,
                    int(spec["layer"]),
                    spec["positions"],
                    original_cache[int(spec["layer"])],
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(
                    patched_text, list(selection["answer_space"])
                )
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
                        "sampled_frame_hash": sampled_hash,
                        "original_parsed": reference["original_parsed"],
                        "reversed_parsed": reference["reversed_parsed"],
                        "patched_text": patched_text,
                        "patched_parsed": patched_parsed,
                        "matches_original_reference": bool(
                            reference["original_parsed"]
                            and patched_parsed == reference["original_parsed"]
                        ),
                        "matches_reversed_baseline": bool(
                            reference["reversed_parsed"]
                            and patched_parsed == reference["reversed_parsed"]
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
        "profile": "h55_qwen3_8b_early_boundary_scan",
        "model": "qwen3_vl_8b_instruct",
        "num_groups": len(sensitive_ids),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "qa_ids": sensitive_ids,
        "layers": LAYERS,
        "anchor_layer": ANCHOR_LAYER,
        "direction": "reversed_recipient_original_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "early_boundary_scan_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--h54-reference-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_8b_instruct")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection_input.read_text(encoding="utf-8"))["rows"]
    reference = json.loads(args.h54_reference_input.read_text(encoding="utf-8"))
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if runner.num_layers != 36 or max(LAYERS) >= runner.num_layers:
            raise ValueError(f"H5.5 expected 36 layers, got {runner.num_layers}")
        result = run_probe(
            runner, selection, reference, args.data_root, args.output_dir, args.max_new_tokens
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
