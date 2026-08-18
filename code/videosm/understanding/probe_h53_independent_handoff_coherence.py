#!/usr/bin/env python3
"""Probe independent NarrativeTrack handoff and L44 coherence confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from data_real_narrativetrack import _prompt
from eval_tasks import parse_answer_by_space
from probe_generation_rescue import generate_unpatched, write_json
from probe_h51_narrativetrack_handoff import (
    DIMENSIONS,
    FORMATS,
    PER_STRATUM,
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


LAYERS = [3, 40, 44, 48]
MECHANISM_LAYERS = [40, 44, 48]
N = 100


def select_unique_stratified_excluding(
    source_rows: list[dict[str, Any]],
    data_root: Path,
    excluded_videos: set[str],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        key = (str(row.get("question_type")), str(row.get("dimension")))
        video_path = str(row.get("video_path", ""))
        if (
            key[0] in FORMATS
            and key[1] in DIMENSIONS
            and video_path not in excluded_videos
            and (data_root / video_path).is_file()
        ):
            strata[key].append(row)
    expected_keys = {(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS}
    if set(strata) != expected_keys:
        raise ValueError("H5.3 NarrativeTrack strata are incomplete")
    for values in strata.values():
        rng.shuffle(values)

    selected: list[dict[str, Any]] = []
    used_videos = set(excluded_videos)
    for key in sorted(expected_keys):
        chosen = []
        for row in strata[key]:
            relative_video = str(row["video_path"])
            if relative_video in used_videos:
                continue
            chosen.append(row)
            used_videos.add(relative_video)
            if len(chosen) == PER_STRATUM:
                break
        if len(chosen) != PER_STRATUM:
            raise ValueError(f"Could not select {PER_STRATUM} new unique videos for {key}")
        selected.extend(chosen)
    rng.shuffle(selected)
    selected_paths = {str(row["video_path"]) for row in selected}
    if len(selected) != N or len(selected_paths) != N or selected_paths & excluded_videos:
        raise ValueError("H5.3 selection independence audit failed")
    return selected


def condition_specs(video_positions: np.ndarray, sequence_length: int) -> list[dict[str, Any]]:
    if len(video_positions) < 1 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be non-empty and ascending")
    post_video = np.arange(int(video_positions[-1]) + 1, sequence_length, dtype=np.int64)
    joint = np.arange(int(video_positions[0]), sequence_length, dtype=np.int64)
    specs = [{"condition": "l3_video_and_downstream", "layer": 3, "positions": joint}]
    for layer in MECHANISM_LAYERS:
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
    selected: list[dict[str, Any]],
    excluded_videos: set[str],
    data_root: Path,
    output_dir: Path,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    selection_rows = []
    for row in selected:
        prompt, answer_space = _prompt(str(row["question"]), str(row["question_type"]))
        selection_rows.append(
            {
                "qa_id": str(row["id"]),
                "relative_video_path": str(row["video_path"]),
                "question_type": str(row["question_type"]),
                "dimension": str(row["dimension"]),
                "expected_answer": str(row["answer"]),
                "answer_space": answer_space,
                "prompt": prompt,
            }
        )
    write_json(output_dir / "selection.json", {"rows": selection_rows})

    for selection in selection_rows:
        qa_id = selection["qa_id"]
        checkpoint = checkpoint_dir / f"{qa_id}.json"
        if checkpoint.exists():
            continue
        try:
            if selection["relative_video_path"] in excluded_videos:
                raise ValueError("H5.3 video overlaps H5.1")
            frames, metadata = load_uniform_frames(data_root / selection["relative_video_path"])
            reversed_frames = frames[::-1].copy()
            if not np.array_equal(frames, reversed_frames[::-1]):
                raise ValueError("Reverse frame multiset audit failed")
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
                "sampled_frame_hash": hashlib.sha256(frames).hexdigest(),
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
            }
            rows = []
            if reversal_sensitive:
                input_ids = original_inputs["input_ids"][0].detach().cpu().numpy()
                video_positions = np.flatnonzero(input_ids == VIDEO_TOKEN_ID).astype(np.int64)
                specs = condition_specs(video_positions, len(input_ids))
                original_cache = capture_residual_inputs(runner, original_inputs, LAYERS)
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
                            "sampled_frame_hash": baseline["sampled_frame_hash"],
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
    selected_paths = {str(row["relative_video_path"]) for row in selection_rows}
    result = {
        "profile": "h53_independent_handoff_coherence",
        "seed": seed,
        "num_groups": len(selected),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "num_unique_videos": len(selected_paths),
        "num_excluded_videos": len(excluded_videos),
        "num_overlap_excluded": len(selected_paths & excluded_videos),
        "layers": LAYERS,
        "mechanism_layers": MECHANISM_LAYERS,
        "direction": "reversed_recipient_original_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "sampled_frames": 16,
        "baseline_rows": baseline_rows,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "independent_handoff_coherence_probe.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--h51-selection-input", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen3_vl_32b_instruct")
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = json.loads((args.data_root / "narrativetrack_qa.json").read_text())
    h51_selection = json.loads(args.h51_selection_input.read_text(encoding="utf-8"))
    excluded_videos = {str(row["relative_video_path"]) for row in h51_selection["rows"]}
    selected = select_unique_stratified_excluding(
        source_rows, args.data_root, excluded_videos, args.seed
    )
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if max(LAYERS) >= runner.num_layers:
            raise ValueError(f"{args.model_key} has only {runner.num_layers} layers")
        result = run_probe(
            runner,
            selected,
            excluded_videos,
            args.data_root,
            args.output_dir,
            args.max_new_tokens,
            args.seed,
        )
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in [
                        "num_groups",
                        "num_completed_groups",
                        "num_unique_videos",
                        "num_overlap_excluded",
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
