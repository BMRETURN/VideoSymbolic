#!/usr/bin/env python3
"""Analyze H1.11 cross-seed H15/H23 generation specialization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import condition_summary, load_json
from analyze_paired_cma import bootstrap_mean_ci


H15 = "h15_matched_a4"
H15_SAME = "h15_shuffled_same_a4"
H15_OPPOSITE = "h15_shuffled_opposite_a4"
H23 = "candidate_matched_a4"


def rows_for(result: dict[str, Any], condition: str) -> list[dict[str, Any]]:
    rows = [row for row in result["rows"] if row["condition"] == condition]
    return sorted(rows, key=lambda row: str(row["group_id"]))


def correctness_vector(rows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    return (
        [str(row["group_id"]) for row in rows],
        np.array(
            [int(row["patched_correct"]) - int(row["baseline_correct"]) for row in rows],
            dtype=np.float64,
        ),
    )


def analyze(
    h15_result: dict[str, Any], h23_result: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if h15_result.get("condition_profile") != "h111":
        raise ValueError("Expected h111 condition profile")
    for name, result in [("H15", h15_result), ("H23", h23_result)]:
        if result.get("failures"):
            raise ValueError(f"{name} failures present: {result['failures']}")
        if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
            raise ValueError(f"{name} result is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in h15_result["rows"]):
        raise ValueError("An H15 hook did not patch exactly once")

    h15_rows = rows_for(h15_result, H15)
    h23_rows = rows_for(h23_result, H23)
    h15_ids, h15_vector = correctness_vector(h15_rows)
    h23_ids, h23_vector = correctness_vector(h23_rows)
    if h15_ids != h23_ids:
        raise ValueError("H15 and H23 group IDs differ")
    for left, right in zip(h15_rows, h23_rows):
        if left["baseline_parsed"] != right["baseline_parsed"]:
            raise ValueError(f"Baseline mismatch for {left['group_id']}")

    same_rows = rows_for(h15_result, H15_SAME)
    opposite_rows = rows_for(h15_result, H15_OPPOSITE)
    same_ids, _same_vector = correctness_vector(same_rows)
    opposite_ids, opposite_vector = correctness_vector(opposite_rows)
    if same_ids != h15_ids or opposite_ids != h15_ids:
        raise ValueError("H15 donor conditions have different group IDs")

    h15_summary = condition_summary(h15_rows)
    h23_summary = condition_summary(h23_rows)
    same_summary = condition_summary(same_rows)
    opposite_summary = condition_summary(opposite_rows)
    a1_summary = condition_summary(rows_for(h15_result, "h15_matched_a1"))
    h15_over_h23 = bootstrap_mean_ci(h15_vector - h23_vector, seed, resamples)
    semantic = bootstrap_mean_ci(h15_vector - opposite_vector, seed + 1, resamples)
    endpoints = {
        "h15_rescue_replication": bool(
            h15_summary["repairs"] >= 5
            and h15_summary["regressions"] <= 1
            and h15_summary["net_gain"] >= 0.15
            and h15_summary["sign_test"]["one_sided_p"] < 0.05
        ),
        "h15_over_h23_generation": bool(
            h15_over_h23["mean"] >= 0.05 and h15_over_h23["ci_low"] > 0
        ),
        "h15_semantic_donor_specificity": bool(
            semantic["mean"] >= 0.10 and semantic["ci_low"] > 0
        ),
    }
    endpoints["functional_crossover"] = all(endpoints.values())
    return {
        "num_groups": len(h15_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "selection_logit_context": {
            "L19H23_marker_contrast": 0.1796875,
            "L19H15_marker_contrast": 0.08333333333333333,
        },
        "condition_summaries": {
            H15: h15_summary,
            H15_SAME: same_summary,
            H15_OPPOSITE: opposite_summary,
            "h15_matched_a1": a1_summary,
            H23: h23_summary,
        },
        "h15_minus_h23": h15_over_h23,
        "h15_matched_minus_opposite": semantic,
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    summaries = result["condition_summaries"]
    h15 = summaries[H15]
    comparison = result["h15_minus_h23"]
    semantic = result["h15_matched_minus_opposite"]
    lines = [
        "# H1.11 H15/H23 Functional Crossover Confirmation",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| H15 rescue replication | {result['endpoints']['h15_rescue_replication']} | repairs={h15['repairs']}, regressions={h15['regressions']}, net={h15['net_gain']:.4f}, one-sided p={h15['sign_test']['one_sided_p']:.6g} | n/a |",
        f"| H15 over H23 generation | {result['endpoints']['h15_over_h23_generation']} | {comparison['mean']:.6f} | [{comparison['ci_low']:.6f}, {comparison['ci_high']:.6f}] |",
        f"| H15 semantic donor specificity | {result['endpoints']['h15_semantic_donor_specificity']} | {semantic['mean']:.6f} | [{semantic['ci_low']:.6f}, {semantic['ci_high']:.6f}] |",
        f"| Functional crossover | {result['endpoints']['functional_crossover']} | n/a | n/a |",
        "",
        "## Generation Outcomes",
        "",
        "| Condition | Accuracy | Repairs | Regressions | Net gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition in [H15, H23, H15_SAME, H15_OPPOSITE, "h15_matched_a1"]:
        item = summaries[condition]
        lines.append(
            f"| {condition} | {item['patched_correct']}/{item['n']} | {item['repairs']} | {item['regressions']} | {item['net_gain']:.4f} |"
        )
    context = result["selection_logit_context"]
    lines.extend(
        [
            "",
            "## Crossover Context",
            "",
            f"- Held-out selection-logit marker contrast: H23=`{context['L19H23_marker_contrast']:.6f}`, H15=`{context['L19H15_marker_contrast']:.6f}`.",
            "- H15 alpha=4 was unobserved on this seed before H1.11; H23 is the immutable H1.9 output.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h15-input", type=Path, required=True)
    parser.add_argument("--h23-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.h15_input), load_json(args.h23_input), args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
