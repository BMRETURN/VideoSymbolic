#!/usr/bin/env python3
"""Test whether persistent-pointer head states repair transient generations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space
from video_runner import VideoModelRunner


COLORS = ["red", "blue", "green", "purple", "orange", "yellow"]
CANDIDATE = (19, 23)
BOTTOM = [(19, 0), (19, 12), (19, 27)]
RANDOM = [(19, 15), (19, 19), (19, 8)]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def align_groups(
    transient: list[dict[str, Any]], persistent: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    persistent_by_id = {str(row["group_id"]): row for row in persistent}
    pairs = []
    for row in transient:
        group_id = str(row["group_id"])
        if group_id not in persistent_by_id:
            raise ValueError(f"Missing persistent group: {group_id}")
        donor = persistent_by_id[group_id]
        for key in ["a1_selection", "a1_feature", "prompt_feature"]:
            if row[key] != donor[key]:
                raise ValueError(f"Mismatched {key} for {group_id}")
        pairs.append((row, donor))
    if len(pairs) != len(persistent):
        raise ValueError("Transient and persistent manifests have different group sets")
    return pairs


def donor_assignments(groups: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Choose deterministic non-self donors, preferring a different target color."""
    ordered = sorted(groups, key=lambda row: str(row["group_id"]))
    assignments: dict[str, dict[str, str]] = {}
    for current in ordered:
        current_id = str(current["group_id"])
        selection = str(current["a1_selection"])
        color = str(current["a1_feature"])
        selections = {
            "same": selection,
            "opposite": "right" if selection == "left" else "left",
        }
        assignments[current_id] = {}
        for mode, desired in selections.items():
            pool = [
                row
                for row in ordered
                if str(row["group_id"]) != current_id
                and str(row["a1_selection"]) == desired
                and str(row["a1_feature"]) != color
            ]
            if not pool:
                pool = [
                    row
                    for row in ordered
                    if str(row["group_id"]) != current_id
                    and str(row["a1_selection"]) == desired
                ]
            if not pool:
                raise ValueError(f"No {mode} donor available for {current_id}")
            index = sum(ord(char) for char in current_id) % len(pool)
            assignments[current_id][mode] = str(pool[index]["group_id"])
    return assignments


def condition_specs_h19(assignments: dict[str, dict[str, str]], group_id: str) -> list[dict[str, Any]]:
    specs = [
        {
            "condition": "candidate_matched_a1",
            "head": CANDIDATE,
            "donor_group_id": group_id,
            "alpha": 1.0,
        },
        {
            "condition": "candidate_shuffled_same_a1",
            "head": CANDIDATE,
            "donor_group_id": assignments[group_id]["same"],
            "alpha": 1.0,
        },
        {
            "condition": "candidate_shuffled_opposite_a1",
            "head": CANDIDATE,
            "donor_group_id": assignments[group_id]["opposite"],
            "alpha": 1.0,
        },
        {
            "condition": "candidate_matched_a2",
            "head": CANDIDATE,
            "donor_group_id": group_id,
            "alpha": 2.0,
        },
        {
            "condition": "candidate_matched_a4",
            "head": CANDIDATE,
            "donor_group_id": group_id,
            "alpha": 4.0,
        },
    ]
    for label, heads in [("bottom", BOTTOM), ("random", RANDOM)]:
        for layer, head in heads:
            specs.append(
                {
                    "condition": f"{label}_L{layer}H{head}_matched_a1",
                    "head": (layer, head),
                    "donor_group_id": group_id,
                    "alpha": 1.0,
                }
            )
    return specs


def condition_specs_h110(assignments: dict[str, dict[str, str]], group_id: str) -> list[dict[str, Any]]:
    specs = [
        {
            "condition": "candidate_matched_a4",
            "head": CANDIDATE,
            "donor_group_id": group_id,
            "alpha": 4.0,
        },
        {
            "condition": "candidate_shuffled_same_a4",
            "head": CANDIDATE,
            "donor_group_id": assignments[group_id]["same"],
            "alpha": 4.0,
        },
        {
            "condition": "candidate_shuffled_opposite_a4",
            "head": CANDIDATE,
            "donor_group_id": assignments[group_id]["opposite"],
            "alpha": 4.0,
        },
        {
            "condition": "candidate_matched_a1",
            "head": CANDIDATE,
            "donor_group_id": group_id,
            "alpha": 1.0,
        },
    ]
    for label, heads in [("bottom", BOTTOM), ("random", RANDOM)]:
        for layer, head in heads:
            specs.append(
                {
                    "condition": f"{label}_L{layer}H{head}_matched_a4",
                    "head": (layer, head),
                    "donor_group_id": group_id,
                    "alpha": 4.0,
                }
            )
    return specs


def condition_specs_h111(assignments: dict[str, dict[str, str]], group_id: str) -> list[dict[str, Any]]:
    head = (19, 15)
    return [
        {
            "condition": "h15_matched_a4",
            "head": head,
            "donor_group_id": group_id,
            "alpha": 4.0,
        },
        {
            "condition": "h15_shuffled_same_a4",
            "head": head,
            "donor_group_id": assignments[group_id]["same"],
            "alpha": 4.0,
        },
        {
            "condition": "h15_shuffled_opposite_a4",
            "head": head,
            "donor_group_id": assignments[group_id]["opposite"],
            "alpha": 4.0,
        },
        {
            "condition": "h15_matched_a1",
            "head": head,
            "donor_group_id": group_id,
            "alpha": 1.0,
        },
    ]


def condition_specs(
    assignments: dict[str, dict[str, str]], group_id: str, profile: str = "h19"
) -> list[dict[str, Any]]:
    if profile == "h19":
        return condition_specs_h19(assignments, group_id)
    if profile == "h110":
        return condition_specs_h110(assignments, group_id)
    if profile == "h111":
        return condition_specs_h111(assignments, group_id)
    raise ValueError(f"Unknown condition profile: {profile}")


def decode_generated(runner: VideoModelRunner, inputs: dict[str, Any], generated_ids: Any) -> str:
    trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
    return runner.processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def generate_unpatched(runner: VideoModelRunner, inputs: dict[str, Any], max_new_tokens: int) -> str:
    with runner._inference_mode():
        generated_ids = runner.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return decode_generated(runner, inputs, generated_ids)


def generate_with_prefill_patch(
    runner: VideoModelRunner,
    inputs: dict[str, Any],
    layer_idx: int,
    head_idx: int,
    recipient_vec: np.ndarray,
    donor_vec: np.ndarray,
    alpha: float,
    max_new_tokens: int,
) -> tuple[str, int]:
    """Patch once at the final prefill token and never during cached decoding."""
    import torch

    attn = runner.layers[layer_idx].self_attn
    start = head_idx * runner.head_dim
    end = (head_idx + 1) * runner.head_dim
    patch = recipient_vec[start:end] + alpha * (donor_vec[start:end] - recipient_vec[start:end])
    patch_tensor = torch.from_numpy(patch).to(runner.device, dtype=attn.o_proj.weight.dtype)
    state = {"calls": 0, "patched": 0}

    def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
        state["calls"] += 1
        if state["patched"]:
            return None
        x = hook_inputs[0]
        x_new = x.clone()
        x_new[0, x.shape[1] - 1, start:end] = patch_tensor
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


def run_rescue(
    runner: VideoModelRunner,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    output_dir: Path,
    fps: float,
    max_new_tokens: int,
    condition_profile: str = "h19",
) -> dict[str, Any]:
    persistent_by_id = {str(row["group_id"]): row for _, row in pairs}
    assignments = donor_assignments(list(persistent_by_id.values()))
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures = []

    required_heads = [CANDIDATE, *BOTTOM, *RANDOM]
    required_layers = sorted({layer for layer, _ in required_heads})
    persistent_cache: dict[str, dict[int, np.ndarray]] = {}
    prompt = str(pairs[0][0]["prompt_feature"])
    for group_id, donor in persistent_by_id.items():
        donor_inputs = runner.make_inputs(str(donor["clean_video"]), prompt, fps=fps)
        captured = runner.capture_layer_attn_input(donor_inputs, token_index=-1)
        persistent_cache[group_id] = {layer: captured[layer] for layer in required_layers}

    for recipient, _matched_donor in pairs:
        group_id = str(recipient["group_id"])
        checkpoint = checkpoint_dir / f"{group_id}.json"
        if checkpoint.exists():
            continue
        try:
            inputs = runner.make_inputs(str(recipient["clean_video"]), str(recipient["prompt_feature"]), fps=fps)
            recipient_all = runner.capture_layer_attn_input(inputs, token_index=-1)
            recipient_cache = {layer: recipient_all[layer] for layer in required_layers}
            baseline_text = generate_unpatched(runner, inputs, max_new_tokens)
            baseline_parsed = parse_answer_by_space(baseline_text, COLORS)
            expected = str(recipient["a1_feature"]).lower()
            rows = []
            for spec in condition_specs(assignments, group_id, condition_profile):
                layer, head = spec["head"]
                donor_group_id = str(spec["donor_group_id"])
                patched_text, hook_patches = generate_with_prefill_patch(
                    runner,
                    inputs,
                    layer,
                    head,
                    recipient_cache[layer],
                    persistent_cache[donor_group_id][layer],
                    float(spec["alpha"]),
                    max_new_tokens,
                )
                patched_parsed = parse_answer_by_space(patched_text, COLORS)
                rows.append(
                    {
                        "group_id": group_id,
                        "condition": spec["condition"],
                        "layer": layer,
                        "head": head,
                        "alpha": spec["alpha"],
                        "donor_group_id": donor_group_id,
                        "donor_selection": persistent_by_id[donor_group_id]["a1_selection"],
                        "donor_feature": persistent_by_id[donor_group_id]["a1_feature"],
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
        "candidate": "L19H23",
        "bottom_heads": [f"L{layer}H{head}" for layer, head in BOTTOM],
        "random_heads": [f"L{layer}H{head}" for layer, head in RANDOM],
        "condition_profile": condition_profile,
        "donor_assignments": assignments,
        "rows": rows,
        "failures": failures,
    }
    write_json(output_dir / "generation_rescue.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-root", type=Path, required=True)
    parser.add_argument("--persistent-root", type=Path, required=True)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--max-groups", type=int, default=24)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--condition-profile", choices=["h19", "h110", "h111"], default="h19")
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
        result = run_rescue(
            runner,
            pairs,
            args.output_dir,
            args.fps,
            args.max_new_tokens,
            args.condition_profile,
        )
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in ["num_groups", "num_completed_groups", "failures"]
                },
                indent=2,
            )
        )
    finally:
        runner.unload()


if __name__ == "__main__":
    main()
