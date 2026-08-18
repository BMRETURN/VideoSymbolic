#!/usr/bin/env python3
"""Probe the frozen Qwen3-VL-8B early handoff on independent H5.1 videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from probe_generation_rescue import generate_unpatched, write_json
from probe_h51_narrativetrack_handoff import _tensor_equal, load_uniform_frames, make_frame_inputs
from probe_residual_token_locus import (
    VIDEO_TOKEN_ID,
    capture_residual_inputs,
    generate_with_residual_patch,
)
from video_runner import VideoModelRunner


LAYERS = [3, 13, 16, 19]
MECHANISM_LAYERS = [13, 16, 19]
N = 100


def condition_specs(
    video_positions: np.ndarray,
    sequence_length: int,
    mechanism_layers: list[int] = MECHANISM_LAYERS,
    reachability_layer: int = 3,
) -> list[dict[str, Any]]:
    if len(video_positions) < 1 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be non-empty and ascending")
    post_video = np.arange(int(video_positions[-1]) + 1, sequence_length, dtype=np.int64)
    joint = np.arange(int(video_positions[0]), sequence_length, dtype=np.int64)
    specs = [
        {
            "condition": f"l{reachability_layer}_video_and_downstream",
            "layer": reachability_layer,
            "positions": joint,
        }
    ]
    for layer in mechanism_layers:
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


def h51_baseline_lookup(reference: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    invariant_keys = [
        "relative_video_path",
        "question_type",
        "dimension",
        "expected_answer",
        "answer_space",
        "prompt",
        "sampled_frame_hash",
        "original_parsed",
        "reversed_parsed",
    ]
    for row in reference["rows"]:
        qa_id = str(row["qa_id"])
        if qa_id in lookup and any(lookup[qa_id][key] != row[key] for key in invariant_keys):
            raise ValueError(f"H5.1 baseline fields vary across conditions for {qa_id}")
        lookup.setdefault(qa_id, row)
    if len(lookup) != N:
        raise ValueError("H5.1 reference must contain 100 unique groups")
    return lookup


def run_probe(
    runner: VideoModelRunner,
    selection_rows: list[dict[str, Any]],
    h51_reference: dict[str, Any],
    discovery_selection: list[dict[str, Any]],
    data_root: Path,
    output_dir: Path,
    max_new_tokens: int,
    layers: list[int] = LAYERS,
    mechanism_layers: list[int] = MECHANISM_LAYERS,
    profile: str = "h56_qwen3_8b_independent_handoff",
    model_name: str = "qwen3_vl_8b_instruct",
    reachability_layer: int = 3,
    allowed_qa_ids: set[str] | None = None,
) -> dict[str, Any]:
    if len(selection_rows) != N or len({row["relative_video_path"] for row in selection_rows}) != N:
        raise ValueError("H5.6 requires the fixed 100 unique H5.1 videos")
    reference_lookup = h51_baseline_lookup(h51_reference)
    discovery_paths = {str(row["relative_video_path"]) for row in discovery_selection}
    overlap = {str(row["relative_video_path"]) for row in selection_rows} & discovery_paths
    if overlap:
        raise ValueError(f"H5.6 videos overlap H5.3-H5.5 discovery data: {sorted(overlap)}")

    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    write_json(output_dir / "selection.json", {"rows": selection_rows})

    for selection in selection_rows:
        qa_id = str(selection["qa_id"])
        if allowed_qa_ids is not None and qa_id not in allowed_qa_ids:
            continue
        checkpoint = checkpoint_dir / f"{qa_id}.json"
        if checkpoint.exists():
            continue
        try:
            reference = reference_lookup[qa_id]
            identity_keys = [
                "relative_video_path",
                "question_type",
                "dimension",
                "expected_answer",
                "answer_space",
                "prompt",
            ]
            if any(selection[key] != reference[key] for key in identity_keys):
                raise ValueError("Fixed H5.1 stimulus identity mismatch")
            frames, metadata = load_uniform_frames(data_root / selection["relative_video_path"])
            reversed_frames = frames[::-1].copy()
            if not np.array_equal(frames, reversed_frames[::-1]):
                raise ValueError("Reverse frame multiset audit failed")
            sampled_hash = hashlib.sha256(frames).hexdigest()
            if sampled_hash != reference["sampled_frame_hash"]:
                raise ValueError("Decoded frames differ from the H5.1 stimulus")
            original_inputs = make_frame_inputs(runner, frames, selection["prompt"])
            reversed_inputs = make_frame_inputs(runner, reversed_frames, selection["prompt"])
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

            original_text = generate_unpatched(runner, original_inputs, max_new_tokens)
            reversed_text = generate_unpatched(runner, reversed_inputs, max_new_tokens)
            answer_space = list(selection["answer_space"])
            original_parsed = parse_answer_by_space(original_text, answer_space)
            reversed_parsed = parse_answer_by_space(reversed_text, answer_space)
            expected = str(selection["expected_answer"]).strip().lower()
            reversal_sensitive = bool(
                original_parsed and reversed_parsed and original_parsed != reversed_parsed
            )
            baseline = {
                **selection,
                "layout_equal": layout_equal,
                "shape_equal": shape_equal,
                "source_total_frames": int(metadata.total_num_frames),
                "source_duration": float(metadata.duration),
                "sampled_frame_hash": sampled_hash,
                "frame_change_mean_abs": float(
                    np.abs(np.diff(frames[:, ::8, ::8].astype(np.float32), axis=0)).mean()
                ),
                "original_text": original_text,
                "original_parsed": original_parsed,
                "original_correct": original_parsed.lower() == expected,
                "reversed_text": reversed_text,
                "reversed_parsed": reversed_parsed,
                "reversed_correct_on_original_label": reversed_parsed.lower() == expected,
                "reversal_sensitive": reversal_sensitive,
                "matches_h51_original_answer": bool(
                    original_parsed and original_parsed == reference["original_parsed"]
                ),
                "matches_h51_reversed_answer": bool(
                    reversed_parsed and reversed_parsed == reference["reversed_parsed"]
                ),
            }
            rows = []
            if reversal_sensitive:
                input_ids = original_inputs["input_ids"][0].detach().cpu().numpy()
                video_positions = np.flatnonzero(input_ids == VIDEO_TOKEN_ID).astype(np.int64)
                original_cache = capture_residual_inputs(runner, original_inputs, layers)
                for spec in condition_specs(
                    video_positions, len(input_ids), mechanism_layers, reachability_layer
                ):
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
            write_json(checkpoint, {"qa_id": qa_id, "baseline": baseline, "rows": rows})
        except Exception as exc:
            failures.append({"qa_id": qa_id, "error": f"{type(exc).__name__}: {exc}"})

    baseline_rows = []
    rows = []
    for checkpoint in sorted(checkpoint_dir.glob("*.json")):
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        baseline_rows.append(payload["baseline"])
        rows.extend(payload["rows"])
    result = {
        "profile": profile,
        "model": model_name,
        "num_groups": len(selection_rows),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "num_unique_videos": len({row["relative_video_path"] for row in selection_rows}),
        "num_overlap_with_discovery": len(overlap),
        "layers": layers,
        "mechanism_layers": mechanism_layers,
        "direction": "reversed_recipient_original_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "sampled_frames": 16,
        "baseline_rows": baseline_rows,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "independent_handoff_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--selection-input", type=Path, required=True)
    parser.add_argument("--h51-reference-input", type=Path, required=True)
    parser.add_argument("--discovery-selection-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_8b_instruct")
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
        if runner.num_layers != 36 or max(LAYERS) >= runner.num_layers:
            raise ValueError(f"H5.6 expected 36 layers, got {runner.num_layers}")
        result = run_probe(
            runner,
            selection,
            reference,
            discovery,
            args.data_root,
            args.output_dir,
            args.max_new_tokens,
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
