#!/usr/bin/env python3
"""Confirm the H1.14 residual video-to-text handoff on held-out groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h112_necessity import condition_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


V12 = "l12_video_all"
T12 = "l12_post_video_text"
V19 = "l19_video_all"
T19 = "l19_post_video_text"
V27 = "l27_video_all"
T27 = "l27_post_video_text"
FULL = ["l12_full_sequence", "l19_full_sequence", "l27_full_sequence"]


def analyze(result: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
    if result.get("surface") != "decoder_layer_input_residual":
        raise ValueError("Unexpected intervention surface")
    if result.get("failures"):
        raise ValueError(f"Held-out handoff failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Held-out handoff run is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A held-out residual hook did not patch exactly once")

    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    expected_ids = [f"binding_{index:04d}" for index in range(24, 48)]
    if group_ids != expected_ids:
        raise ValueError("H1.14b must contain only binding_0024 through binding_0047")
    conditions = sorted({str(row["condition"]) for row in result["rows"]})
    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in result["rows"]}
    vectors = {}
    summaries = {}
    for condition in conditions:
        rows = [lookup[(group_id, condition)] for group_id in group_ids]
        vectors[condition] = np.array(
            [int(row["baseline_correct"]) - int(row["patched_correct"]) for row in rows],
            dtype=np.float64,
        )
        summary = condition_summary(rows)
        summary["transient_reference_agreement"] = sum(
            bool(row["matches_transient_reference"]) for row in rows
        ) / len(rows)
        summaries[condition] = summary

    l12_dominance = bootstrap_mean_ci(vectors[V12] - vectors[T12], seed, resamples)
    l27_dominance = bootstrap_mean_ci(vectors[T27] - vectors[V27], seed + 1, resamples)
    crossover_vector = (vectors[V12] - vectors[T12]) + (vectors[T27] - vectors[V27])
    crossover = bootstrap_mean_ci(crossover_vector, seed + 2, resamples)
    video_early_to_mid = bootstrap_mean_ci(vectors[V12] - vectors[V19], seed + 3, resamples)
    text_late_to_mid = bootstrap_mean_ci(vectors[T27] - vectors[T19], seed + 4, resamples)
    positive_control = all(
        summaries[condition]["transient_reference_agreement"] == 1.0
        and summaries[condition]["parsed_rate"] >= 0.95
        for condition in FULL
    )
    claim_conditions = [V12, T12, V27, T27]
    diversity_valid = all(
        summaries[condition]["parsed_rate"] >= 0.95
        and len(summaries[condition]["patched_answer_counts"]) >= 3
        for condition in claim_conditions
    )
    endpoints = {
        "l12_video_dominance": bool(
            l12_dominance["mean"] >= 0.15 and l12_dominance["ci_low"] > 0
        ),
        "l27_text_dominance": bool(
            l27_dominance["mean"] >= 0.15 and l27_dominance["ci_low"] > 0
        ),
        "video_to_text_crossover": bool(
            crossover["mean"] >= 0.30 and crossover["ci_low"] > 0
        ),
        "full_sequence_positive_control": bool(positive_control),
    }
    endpoints["all_confirmatory"] = all(endpoints.values()) and diversity_valid
    video_order = summaries[V12]["net_harm"] > summaries[V19]["net_harm"] > summaries[V27]["net_harm"]
    text_order = summaries[T12]["net_harm"] < summaries[T19]["net_harm"] < summaries[T27]["net_harm"]
    baseline_rows = [lookup[(group_id, V12)] for group_id in group_ids]
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "baseline": {
            "persistent_correct": sum(bool(row["baseline_correct"]) for row in baseline_rows),
            "transient_correct": sum(bool(row["transient_reference_correct"]) for row in baseline_rows),
            "persistent_only": sum(
                row["baseline_correct"] and (not row["transient_reference_correct"])
                for row in baseline_rows
            ),
            "transient_only": sum(
                (not row["baseline_correct"]) and row["transient_reference_correct"]
                for row in baseline_rows
            ),
        },
        "condition_summaries": summaries,
        "contrasts": {
            "l12_video_minus_text": l12_dominance,
            "l27_text_minus_video": l27_dominance,
            "crossover_difference_in_differences": crossover,
            "l12_video_minus_l19_video": video_early_to_mid,
            "l27_text_minus_l19_text": text_late_to_mid,
        },
        "ordered_transition": {
            "video_l12_gt_l19_gt_l27": video_order,
            "text_l12_lt_l19_lt_l27": text_order,
            "both_orders": video_order and text_order,
        },
        "diversity_valid": diversity_valid,
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    contrasts = result["contrasts"]
    lines = [
        "# H1.14b Held-Out Residual Handoff Confirmation",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
    ]
    for key, label, contrast in [
        ("l12_video_dominance", "L12 video dominance", "l12_video_minus_text"),
        ("l27_text_dominance", "L27 text dominance", "l27_text_minus_video"),
        ("video_to_text_crossover", "Video-to-text crossover", "crossover_difference_in_differences"),
    ]:
        item = contrasts[contrast]
        lines.append(
            f"| {label} | {result['endpoints'][key]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| Full-sequence positive control | {result['endpoints']['full_sequence_positive_control']} | n/a | n/a |",
            f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            "## Harm by Layer and Token Region",
            "",
            "| Layer | Video harm | Post-text harm | Video damages | Text damages |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for layer, video, text in [(12, V12, T12), (19, V19, T19), (27, V27, T27)]:
        v = result["condition_summaries"][video]
        t = result["condition_summaries"][text]
        lines.append(
            f"| {layer} | {v['net_harm']:.4f} | {t['net_harm']:.4f} | {v['damages']} | {t['damages']} |"
        )
    baseline = result["baseline"]
    lines.extend(
        [
            "",
            "## Audits",
            "",
            f"- Held-out persistent/transient correct: `{baseline['persistent_correct']}/24 -> {baseline['transient_correct']}/24`.",
            f"- Ordered video decline: `{result['ordered_transition']['video_l12_gt_l19_gt_l27']}`.",
            f"- Ordered text rise: `{result['ordered_transition']['text_l12_lt_l19_lt_l27']}`.",
            f"- Diversity valid: `{result['diversity_valid']}`.",
            "- Discovery groups are excluded from every estimate above.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.input), args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
