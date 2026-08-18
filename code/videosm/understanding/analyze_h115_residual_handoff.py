#!/usr/bin/env python3
"""Analyze Qwen3-VL residual handoff screens and held-out confirmations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h112_necessity import condition_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_residual_token_locus import parse_layers


def _condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def analyze(
    result: dict[str, Any],
    layers: list[int],
    split: str,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if len(layers) != 3:
        raise ValueError("H1.15 requires exactly three frozen layers")
    if result.get("surface") != "decoder_layer_input_residual":
        raise ValueError("Unexpected intervention surface")
    if result.get("failures"):
        raise ValueError(f"Residual handoff failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Residual handoff run is incomplete")
    if list(result.get("layers", [])) != layers or not result.get("core_only"):
        raise ValueError("Run does not match the frozen layers/core-only design")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A residual hook did not patch exactly once")

    start = 0 if split == "screen" else 24
    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    expected_ids = [f"binding_{index:04d}" for index in range(start, start + 24)]
    if group_ids != expected_ids:
        raise ValueError(f"Unexpected group IDs for {split}")
    expected_conditions = {
        _condition(layer, region)
        for layer in layers
        for region in ("video_all", "post_video_text", "full_sequence")
    }
    conditions = {str(row["condition"]) for row in result["rows"]}
    if conditions != expected_conditions:
        raise ValueError("Conditions do not match the frozen nine-condition design")

    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in result["rows"]}
    vectors: dict[str, np.ndarray] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for condition in sorted(conditions):
        rows = [lookup[(group_id, condition)] for group_id in group_ids]
        vectors[condition] = np.array(
            [int(row["baseline_correct"]) - int(row["patched_correct"]) for row in rows],
            dtype=np.float64,
        )
        summary = condition_summary(rows)
        summary["transient_reference_agreement"] = sum(
            bool(row["matches_transient_reference"]) for row in rows
        ) / len(rows)
        summary["num_positions"] = sorted({int(row["num_positions"]) for row in rows})
        summaries[condition] = summary

    early, middle, late = layers
    early_video = _condition(early, "video_all")
    early_text = _condition(early, "post_video_text")
    middle_video = _condition(middle, "video_all")
    middle_text = _condition(middle, "post_video_text")
    late_video = _condition(late, "video_all")
    late_text = _condition(late, "post_video_text")
    full = [_condition(layer, "full_sequence") for layer in layers]
    early_dominance = bootstrap_mean_ci(
        vectors[early_video] - vectors[early_text], seed, resamples
    )
    late_dominance = bootstrap_mean_ci(
        vectors[late_text] - vectors[late_video], seed + 1, resamples
    )
    crossover = bootstrap_mean_ci(
        (vectors[early_video] - vectors[early_text])
        + (vectors[late_text] - vectors[late_video]),
        seed + 2,
        resamples,
    )
    early_to_middle = bootstrap_mean_ci(
        vectors[early_video] - vectors[middle_video], seed + 3, resamples
    )
    late_to_middle = bootstrap_mean_ci(
        vectors[late_text] - vectors[middle_text], seed + 4, resamples
    )
    positive_control = all(
        summaries[condition]["transient_reference_agreement"] == 1.0
        and summaries[condition]["parsed_rate"] >= 0.95
        for condition in full
    )
    claim_conditions = [early_video, early_text, late_video, late_text]
    diversity_valid = all(
        summaries[condition]["parsed_rate"] >= 0.95
        and len(summaries[condition]["patched_answer_counts"]) >= 3
        for condition in claim_conditions
    )
    screen_gate = bool(
        positive_control
        and early_dominance["mean"] > 0
        and late_dominance["mean"] > 0
        and crossover["mean"] > 0
        and diversity_valid
    )
    confirmatory = {
        "early_video_dominance": bool(
            early_dominance["mean"] >= 0.15 and early_dominance["ci_low"] > 0
        ),
        "late_text_dominance": bool(
            late_dominance["mean"] >= 0.15 and late_dominance["ci_low"] > 0
        ),
        "video_to_text_crossover": bool(
            crossover["mean"] >= 0.30 and crossover["ci_low"] > 0
        ),
        "full_sequence_positive_control": bool(positive_control),
    }
    confirmatory["all_confirmatory"] = all(confirmatory.values()) and diversity_valid
    baseline_rows = [lookup[(group_id, early_video)] for group_id in group_ids]
    return {
        "split": split,
        "layers": layers,
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "baseline": {
            "persistent_correct": sum(bool(row["baseline_correct"]) for row in baseline_rows),
            "transient_correct": sum(
                bool(row["transient_reference_correct"]) for row in baseline_rows
            ),
            "persistent_only": sum(
                row["baseline_correct"] and not row["transient_reference_correct"]
                for row in baseline_rows
            ),
            "transient_only": sum(
                not row["baseline_correct"] and row["transient_reference_correct"]
                for row in baseline_rows
            ),
        },
        "condition_summaries": summaries,
        "contrasts": {
            "early_video_minus_text": early_dominance,
            "late_text_minus_video": late_dominance,
            "crossover_difference_in_differences": crossover,
            "early_video_minus_middle_video": early_to_middle,
            "late_text_minus_middle_text": late_to_middle,
        },
        "screen_gate": screen_gate,
        "diversity_valid": diversity_valid,
        "confirmatory_endpoints": confirmatory,
        "ordered_transition": {
            "video_early_gt_middle_gt_late": summaries[early_video]["net_harm"]
            > summaries[middle_video]["net_harm"]
            > summaries[late_video]["net_harm"],
            "text_early_lt_middle_lt_late": summaries[early_text]["net_harm"]
            < summaries[middle_text]["net_harm"]
            < summaries[late_text]["net_harm"],
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    split = result["split"]
    layers = result["layers"]
    baseline = result["baseline"]
    lines = [
        f"# H1.15 Qwen3-VL-32B Residual Handoff: {split.title()}",
        "",
        "## Integrity",
        "",
        f"- Layers: `{layers}`; groups: `{result['num_groups']}`.",
        f"- Persistent/transient correct: `{baseline['persistent_correct']}/24 -> {baseline['transient_correct']}/24`.",
        f"- Full-sequence reachability: `{result['confirmatory_endpoints']['full_sequence_positive_control']}`.",
        f"- Parse and answer diversity: `{result['diversity_valid']}`.",
        "",
        "## Harm by Layer and Token Region",
        "",
        "| Layer | Video harm | Text harm | Video damages | Text damages | Full transient agreement |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for layer in layers:
        video = result["condition_summaries"][_condition(layer, "video_all")]
        text = result["condition_summaries"][_condition(layer, "post_video_text")]
        full = result["condition_summaries"][_condition(layer, "full_sequence")]
        lines.append(
            f"| {layer} | {video['net_harm']:.4f} | {text['net_harm']:.4f} | {video['damages']} | {text['damages']} | {full['transient_reference_agreement']:.3f} |"
        )
    threshold_line = (
        f"- Numerically meets held-out thresholds (non-confirmatory on screen): `{result['confirmatory_endpoints']['all_confirmatory']}`."
        if split == "screen"
        else f"- All held-out confirmatory endpoints: `{result['confirmatory_endpoints']['all_confirmatory']}`."
    )
    lines.extend(
        [
            "",
            "## Contrasts",
            "",
            "| Contrast | Mean | 95% paired-bootstrap CI |",
            "|---|---:|---:|",
        ]
    )
    for label, key in [
        ("Early video minus text", "early_video_minus_text"),
        ("Late text minus video", "late_text_minus_video"),
        ("Crossover difference-in-differences", "crossover_difference_in_differences"),
    ]:
        item = result["contrasts"][key]
        lines.append(f"| {label} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |")
    lines.extend(
        [
            "",
            f"- Screen unlock gate: `{result['screen_gate']}`.",
            threshold_line,
            f"- Ordered video decline: `{result['ordered_transition']['video_early_gt_middle_gt_late']}`.",
            f"- Ordered text rise: `{result['ordered_transition']['text_early_lt_middle_lt_late']}`.",
            "- Full-sequence conditions are reachability controls, not localized mechanisms.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--layers", type=parse_layers, required=True)
    parser.add_argument("--split", choices=["screen", "confirmation"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.input), args.layers, args.split, args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
