#!/usr/bin/env python3
"""Reverse-transplant transient states into persistent video generations."""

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


CONDITIONS = {
    "reverse_h15": [(19, 15)],
    "reverse_h23": [(19, 23)],
    "reverse_joint_h15_h23": [(19, 15), (19, 23)],
    "control_L19H0": [(19, 0)],
    "control_L19H12": [(19, 12)],
    "control_L19H27": [(19, 27)],
    "control_L19H19": [(19, 19)],
    "control_L19H8": [(19, 8)],
}

SCANNED8 = [0, 4, 8, 12, 15, 19, 23, 27]
RANDOM8 = [6, 9, 10, 11, 16, 20, 29, 30]
CONDITIONS_H113 = {
    "l19_pair": [(19, 15), (19, 23)],
    "l19_scanned8": [(19, head) for head in SCANNED8],
    "l19_random8": [(19, head) for head in RANDOM8],
    "l19_full32": [(19, head) for head in range(32)],
    "l18_full32": [(18, head) for head in range(32)],
    "l20_full32": [(20, head) for head in range(32)],
}


def generate_with_reverse_patch(
    runner: VideoModelRunner,
    inputs: dict[str, Any],
    heads: list[tuple[int, int]],
    persistent_vec: np.ndarray,
    transient_vec: np.ndarray,
    max_new_tokens: int,
) -> tuple[str, int]:
    import torch

    layers = {layer for layer, _head in heads}
    if len(layers) != 1:
        raise ValueError("Joint reverse patch currently requires one shared layer")
    layer_idx = next(iter(layers))
    attn = runner.layers[layer_idx].self_attn
    patches = []
    for _layer, head in heads:
        start = head * runner.head_dim
        end = (head + 1) * runner.head_dim
        vector = persistent_vec[start:end] + (transient_vec[start:end] - persistent_vec[start:end])
        patches.append((start, end, torch.from_numpy(vector).to(runner.device, dtype=attn.o_proj.weight.dtype)))
    state = {"patched": 0}

    def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if state["patched"]:
            return None
        x = hook_inputs[0]
        x_new = x.clone()
        token_index = x.shape[1] - 1
        for start, end, vector in patches:
            x_new[0, token_index, start:end] = vector
        state["patched"] += 1
        return (x_new,)

    handle = attn.o_proj.register_forward_pre_hook(_hook)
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


def run_necessity(
    runner: VideoModelRunner,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    output_dir: Path,
    fps: float,
    max_new_tokens: int,
    condition_profile: str = "h112",
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    conditions = CONDITIONS if condition_profile == "h112" else CONDITIONS_H113
    required_layers = sorted({layer for heads in conditions.values() for layer, _head in heads})
    transient_cache: dict[str, dict[int, np.ndarray]] = {}

    for transient, _persistent in pairs:
        group_id = str(transient["group_id"])
        inputs = runner.make_inputs(str(transient["clean_video"]), str(transient["prompt_feature"]), fps=fps)
        captured = runner.capture_layer_attn_input(inputs, token_index=-1)
        transient_cache[group_id] = {layer: captured[layer] for layer in required_layers}

    for transient, persistent in pairs:
        group_id = str(persistent["group_id"])
        checkpoint = checkpoint_dir / f"{group_id}.json"
        if checkpoint.exists():
            continue
        try:
            inputs = runner.make_inputs(
                str(persistent["clean_video"]), str(persistent["prompt_feature"]), fps=fps
            )
            captured = runner.capture_layer_attn_input(inputs, token_index=-1)
            persistent_cache = {layer: captured[layer] for layer in required_layers}
            baseline_text = generate_unpatched(runner, inputs, max_new_tokens)
            baseline_parsed = parse_answer_by_space(baseline_text, COLORS)
            expected = str(persistent["a1_feature"]).lower()
            rows = []
            for condition, heads in conditions.items():
                layer = heads[0][0]
                patched_text, hook_patches = generate_with_reverse_patch(
                    runner,
                    inputs,
                    heads,
                    persistent_cache[layer],
                    transient_cache[group_id][layer],
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, COLORS)
                rows.append(
                    {
                        "group_id": group_id,
                        "condition": condition,
                        "heads": [f"L{layer}H{head}" for layer, head in heads],
                        "expected_answer": expected,
                        "baseline_text": baseline_text,
                        "baseline_parsed": baseline_parsed,
                        "baseline_correct": baseline_parsed == expected,
                        "patched_text": patched_text,
                        "patched_parsed": patched_parsed,
                        "patched_correct": patched_parsed == expected,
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
        "answer_space": COLORS,
        "direction": "persistent_recipient_transient_donor",
        "alpha": 1.0,
        "condition_profile": condition_profile,
        "conditions": {key: [f"L{layer}H{head}" for layer, head in value] for key, value in conditions.items()},
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "generation_necessity.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-root", type=Path, required=True)
    parser.add_argument("--persistent-root", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--max-groups", type=int, default=48)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--condition-profile", choices=["h112", "h113"], default="h112")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transient = load_jsonl(args.transient_root / "data_controlled" / "controlled_cma_manifest.jsonl")[
        : args.max_groups
    ]
    persistent = load_jsonl(args.persistent_root / "data_controlled" / "controlled_cma_manifest.jsonl")[
        : args.max_groups
    ]
    pairs = align_groups(transient, persistent)
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        result = run_necessity(
            runner,
            pairs,
            args.output_dir,
            args.fps,
            args.max_new_tokens,
            args.condition_profile,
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
