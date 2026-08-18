#!/usr/bin/env python3
"""Single-head matched, reverse, and shuffled-donor CMA controls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from video_runner import VideoModelRunner


MODES = ["matched_forward", "matched_reverse", "shuffled_same_label", "shuffled_opposite_label"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def parse_heads(value: str) -> list[tuple[int, int]]:
    heads = []
    for item in value.split(","):
        layer, head = item.strip().split(":")
        heads.append((int(layer), int(head)))
    return heads


def donor_assignments(groups: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    by_star: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in groups:
        by_star[str(group["a1_star_selection"]).lower()].append(group)
    for values in by_star.values():
        values.sort(key=lambda row: str(row["group_id"]))

    assignments: dict[str, dict[str, dict[str, Any]]] = {}
    for group in groups:
        group_id = str(group["group_id"])
        source = str(group["a1_selection"]).lower()
        target = str(group["a1_star_selection"]).lower()

        same_pool = by_star[target]
        same_index = next(i for i, row in enumerate(same_pool) if str(row["group_id"]) == group_id)
        same = same_pool[(same_index + 1) % len(same_pool)]
        opposite_pool = by_star[source]
        opposite = opposite_pool[sum(ord(char) for char in group_id) % len(opposite_pool)]
        if str(opposite["group_id"]) == group_id:
            opposite = opposite_pool[(opposite_pool.index(opposite) + 1) % len(opposite_pool)]
        assignments[group_id] = {"same": same, "opposite": opposite}
    return assignments


def _base_logits(runner: VideoModelRunner, inputs: dict[str, Any]) -> np.ndarray:
    with runner._inference_mode():
        output = runner.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    return output.logits.detach().float().cpu().numpy()[0, -1, :]


def evaluate_mode(
    runner: VideoModelRunner,
    group: dict[str, Any],
    donor: dict[str, Any],
    mode: str,
    heads: list[tuple[int, int]],
    fps: float,
) -> list[dict[str, Any]]:
    prompt = str(group["prompt_selection"])
    source = str(group["a1_selection"]).lower()
    target = str(group["a1_star_selection"]).lower()
    if mode == "matched_reverse":
        base_video = str(group["swap_id_video"])
        donor_video = str(group["clean_video"])
        source, target = target, source
    else:
        base_video = str(group["clean_video"])
        donor_video = str(donor["swap_id_video"])

    base_inputs = runner.make_inputs(base_video, prompt, fps=fps)
    donor_inputs = runner.make_inputs(donor_video, prompt, fps=fps)
    source_id = runner.token_id_for_word(source)
    target_id = runner.token_id_for_word(target)
    logits = _base_logits(runner, base_inputs)
    base_term = float(logits[target_id] - logits[source_id])
    donor_by_layer = runner.capture_layer_attn_input(donor_inputs, token_index=-1)

    rows = []
    for layer, head in heads:
        start = head * runner.head_dim
        end = (head + 1) * runner.head_dim
        patched = runner.forward_with_single_head_patch(
            base_inputs,
            layer_idx=layer,
            head_idx=head,
            token_index=-1,
            patch_vec=donor_by_layer[layer][start:end],
        )
        effect = float((patched[target_id] - patched[source_id]) - base_term)
        rows.append(
            {
                "group_id": group["group_id"],
                "mode": mode,
                "source_label": source,
                "target_label": target,
                "donor_group_id": donor["group_id"],
                "layer": layer,
                "head": head,
                "effect": effect,
            }
        )
    return rows


def run_controls(
    runner: VideoModelRunner,
    groups: list[dict[str, Any]],
    heads: list[tuple[int, int]],
    output_dir: Path,
    fps: float,
) -> dict[str, Any]:
    assignments = donor_assignments(groups)
    checkpoint_dir = output_dir / "group_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    failures = []

    for group in groups:
        group_id = str(group["group_id"])
        checkpoint = checkpoint_dir / f"{group_id}.json"
        if checkpoint.exists():
            continue
        rows = []
        try:
            rows.extend(evaluate_mode(runner, group, group, "matched_forward", heads, fps))
            rows.extend(evaluate_mode(runner, group, group, "matched_reverse", heads, fps))
            rows.extend(
                evaluate_mode(
                    runner,
                    group,
                    assignments[group_id]["same"],
                    "shuffled_same_label",
                    heads,
                    fps,
                )
            )
            rows.extend(
                evaluate_mode(
                    runner,
                    group,
                    assignments[group_id]["opposite"],
                    "shuffled_opposite_label",
                    heads,
                    fps,
                )
            )
            write_json(checkpoint, {"group_id": group_id, "rows": rows})
        except Exception as exc:
            failures.append({"group_id": group_id, "error": f"{type(exc).__name__}: {exc}"})

    all_rows = []
    for checkpoint in sorted(checkpoint_dir.glob("*.json")):
        all_rows.extend(json.loads(checkpoint.read_text(encoding="utf-8"))["rows"])
    aggregate: dict[str, Any] = {}
    for mode in MODES:
        aggregate[mode] = {}
        for layer, head in heads:
            values = [
                row["effect"]
                for row in all_rows
                if row["mode"] == mode and row["layer"] == layer and row["head"] == head
            ]
            aggregate[mode][f"L{layer}H{head}"] = {
                "n": len(values),
                "mean": float(np.mean(values)) if values else None,
                "positive": int(np.sum(np.asarray(values) > 0)),
            }
    result = {
        "num_groups": len(groups),
        "num_completed_groups": len(list(checkpoint_dir.glob("*.json"))),
        "heads": [{"layer": layer, "head": head} for layer, head in heads],
        "modes": MODES,
        "rows": all_rows,
        "aggregate": aggregate,
        "failures": failures,
    }
    write_json(output_dir / "cma_donor_controls.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--heads", required=True)
    parser.add_argument("--max-groups", type=int, default=24)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = load_jsonl(args.run_root / "data_controlled" / "controlled_cma_manifest.jsonl")[: args.max_groups]
    runner = VideoModelRunner(args.model_key, args.checkpoints_root)
    try:
        runner.load()
        result = run_controls(runner, groups, parse_heads(args.heads), args.output_dir, args.fps)
        print(json.dumps({k: result[k] for k in ["num_groups", "num_completed_groups", "failures"]}, indent=2))
    finally:
        runner.unload()


if __name__ == "__main__":
    main()
