#!/usr/bin/env python3
"""Screen residual-stream token positions for natural pointer necessity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from probe_generation_rescue import (
    COLORS,
    align_groups,
    decode_generated,
    generate_unpatched,
    load_jsonl,
    write_json,
)
from video_runner import VideoModelRunner


LAYERS = [12, 19, 27]
VIDEO_TOKEN_ID = 151656


def parse_layers(value: str) -> list[int]:
    layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(layers) != 3 or len(set(layers)) != 3 or layers != sorted(layers):
        raise argparse.ArgumentTypeError("--layers must contain three unique ascending indices")
    if layers[0] < 0:
        raise argparse.ArgumentTypeError("--layers cannot contain negative indices")
    return layers


def condition_specs(
    video_positions: np.ndarray,
    sequence_length: int,
    layers: list[int] | None = None,
    include_middle_controls: bool = True,
) -> list[dict[str, Any]]:
    if len(video_positions) < 4 or np.any(np.diff(video_positions) <= 0):
        raise ValueError("Video positions must be a non-empty ascending token span")
    layers = LAYERS if layers is None else layers
    post_video = np.arange(int(video_positions[-1]) + 1, sequence_length, dtype=np.int64)
    full = np.arange(sequence_length, dtype=np.int64)
    specs = []
    for layer in layers:
        specs.extend(
            [
                {"condition": f"l{layer}_video_all", "layer": layer, "positions": video_positions},
                {"condition": f"l{layer}_post_video_text", "layer": layer, "positions": post_video},
                {"condition": f"l{layer}_full_sequence", "layer": layer, "positions": full},
            ]
        )
    if include_middle_controls:
        middle = layers[1]
        first_quarter = len(video_positions) // 4
        specs.extend(
            [
                {
                    "condition": f"l{middle}_video_early_quarter",
                    "layer": middle,
                    "positions": video_positions[:first_quarter],
                },
                {
                    "condition": f"l{middle}_video_late_three_quarters",
                    "layer": middle,
                    "positions": video_positions[first_quarter:],
                },
                {
                    "condition": f"l{middle}_final_token",
                    "layer": middle,
                    "positions": np.array([sequence_length - 1], dtype=np.int64),
                },
            ]
        )
    return specs


def capture_residual_inputs(
    runner: VideoModelRunner, inputs: dict[str, Any], layers: list[int]
) -> dict[int, np.ndarray]:
    cache: dict[int, np.ndarray] = {}
    handles = []

    def make_hook(layer: int):
        def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> None:
            cache[layer] = hook_inputs[0][0].detach().float().cpu().numpy().copy()

        return _hook

    for layer in layers:
        handles.append(runner.layers[layer].register_forward_pre_hook(make_hook(layer)))
    try:
        with runner._inference_mode():
            runner.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return cache


def generate_with_residual_patch(
    runner: VideoModelRunner,
    inputs: dict[str, Any],
    layer: int,
    positions: np.ndarray,
    donor_sequence: np.ndarray,
    max_new_tokens: int,
) -> tuple[str, int]:
    import torch

    layer_module = runner.layers[layer]
    layer_device = next(layer_module.parameters()).device
    position_tensor = torch.from_numpy(positions).to(layer_device, dtype=torch.long)
    donor_tensor = torch.from_numpy(donor_sequence[positions]).to(
        layer_device, dtype=next(layer_module.parameters()).dtype
    )
    state = {"patched": 0}

    def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if state["patched"]:
            return None
        hidden = hook_inputs[0]
        if hidden.shape[1] != donor_sequence.shape[0]:
            raise ValueError(
                f"Prefill length {hidden.shape[1]} does not match donor {donor_sequence.shape[0]}"
            )
        patched = hidden.clone()
        patched[0, position_tensor, :] = donor_tensor
        state["patched"] += 1
        return (patched, *hook_inputs[1:])

    handle = layer_module.register_forward_pre_hook(_hook)
    try:
        with runner._inference_mode():
            generated_ids = runner.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        text = decode_generated(runner, inputs, generated_ids)
    finally:
        handle.remove()
    return text, int(state["patched"])


def run_screen(
    runner: VideoModelRunner,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    output_dir: Path,
    fps: float,
    max_new_tokens: int,
    layers: list[int] | None = None,
    core_only: bool = False,
) -> dict[str, Any]:
    layers = LAYERS if layers is None else layers
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures = []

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
            specs = condition_specs(
                video_positions,
                len(persistent_ids),
                layers=layers,
                include_middle_controls=not core_only,
            )
            donor_sequences = capture_residual_inputs(runner, transient_inputs, layers)
            persistent_text = generate_unpatched(runner, persistent_inputs, max_new_tokens)
            transient_text = generate_unpatched(runner, transient_inputs, max_new_tokens)
            persistent_parsed = parse_answer_by_space(persistent_text, COLORS)
            transient_parsed = parse_answer_by_space(transient_text, COLORS)
            expected = str(persistent["a1_feature"]).lower()
            rows = []
            for spec in specs:
                patched_text, hook_patches = generate_with_residual_patch(
                    runner,
                    persistent_inputs,
                    int(spec["layer"]),
                    spec["positions"],
                    donor_sequences[int(spec["layer"])],
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, COLORS)
                rows.append(
                    {
                        "group_id": group_id,
                        "condition": spec["condition"],
                        "layer": spec["layer"],
                        "num_positions": int(len(spec["positions"])),
                        "expected_answer": expected,
                        "baseline_text": persistent_text,
                        "baseline_parsed": persistent_parsed,
                        "baseline_correct": persistent_parsed == expected,
                        "transient_reference_text": transient_text,
                        "transient_reference_parsed": transient_parsed,
                        "transient_reference_correct": transient_parsed == expected,
                        "patched_text": patched_text,
                        "patched_parsed": patched_parsed,
                        "patched_correct": patched_parsed == expected,
                        "matches_transient_reference": patched_parsed == transient_parsed,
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
        "num_groups": len(pairs),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "group_ids": [str(transient["group_id"]) for transient, _persistent in pairs],
        "direction": "persistent_recipient_transient_donor",
        "surface": "decoder_layer_input_residual",
        "alpha": 1.0,
        "video_token_id": VIDEO_TOKEN_ID,
        "layers": layers,
        "core_only": core_only,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "residual_token_locus.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-root", type=Path, required=True)
    parser.add_argument("--persistent-root", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--start-group", type=int, default=0)
    parser.add_argument("--max-groups", type=int, default=24)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--layers", type=parse_layers, default=LAYERS)
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transient_all = load_jsonl(
        args.transient_root / "data_controlled" / "controlled_cma_manifest.jsonl"
    )
    persistent_all = load_jsonl(
        args.persistent_root / "data_controlled" / "controlled_cma_manifest.jsonl"
    )
    end = args.start_group + args.max_groups
    transient = transient_all[args.start_group:end]
    persistent = persistent_all[args.start_group:end]
    pairs = align_groups(transient, persistent)
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        if args.layers[-1] >= runner.num_layers:
            raise ValueError(
                f"Requested layer {args.layers[-1]} but {args.model_key} has {runner.num_layers} layers"
            )
        result = run_screen(
            runner,
            pairs,
            args.output_dir,
            args.fps,
            args.max_new_tokens,
            layers=args.layers,
            core_only=args.core_only,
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
