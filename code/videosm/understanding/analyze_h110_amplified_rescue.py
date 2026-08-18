#!/usr/bin/env python3
"""Analyze held-out H1.10 amplified generation rescue confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import (
    condition_summary,
    condition_vectors,
    exact_sign_test,
    load_json,
)
from analyze_paired_cma import bootstrap_mean_ci


CANDIDATE = "candidate_matched_a4"
SAME = "candidate_shuffled_same_a4"
OPPOSITE = "candidate_shuffled_opposite_a4"
CONTROL_PREFIXES = ("bottom_", "random_")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def paired_attribute_behavior(
    transient: list[dict[str, Any]], persistent: list[dict[str, Any]]
) -> dict[str, Any]:
    def attribute_map(rows: list[dict[str, Any]]) -> dict[str, bool]:
        return {
            str(row["group_id"]): str(row["parsed_answer"]).lower() == str(row["expected_answer"]).lower()
            for row in rows
            if row.get("task_type") == "attribute_tracking"
        }

    transient_map = attribute_map(transient)
    persistent_map = attribute_map(persistent)
    group_ids = sorted(set(transient_map) & set(persistent_map))
    if len(group_ids) != len(transient_map) or len(group_ids) != len(persistent_map):
        raise ValueError("Behavior arms do not contain identical attribute groups")
    persistent_only = sum((not transient_map[x]) and persistent_map[x] for x in group_ids)
    transient_only = sum(transient_map[x] and (not persistent_map[x]) for x in group_ids)
    return {
        "n": len(group_ids),
        "transient_correct": sum(transient_map.values()),
        "persistent_correct": sum(persistent_map.values()),
        "persistent_only": persistent_only,
        "transient_only": transient_only,
        "accuracy_delta": (persistent_only - transient_only) / len(group_ids),
        "sign_test": exact_sign_test(persistent_only, transient_only),
    }


def analyze(
    result: dict[str, Any],
    transient_predictions: list[dict[str, Any]],
    persistent_predictions: list[dict[str, Any]],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if result.get("condition_profile") != "h110":
        raise ValueError("Expected h110 condition profile")
    if result.get("failures"):
        raise ValueError(f"Generation failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Generation rescue is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A generation hook did not patch exactly once")

    group_ids, vectors = condition_vectors(result)
    rows_by_condition = {
        condition: [row for row in result["rows"] if row["condition"] == condition]
        for condition in sorted(vectors)
    }
    summaries = {condition: condition_summary(rows) for condition, rows in rows_by_condition.items()}
    controls = [condition for condition in vectors if condition.startswith(CONTROL_PREFIXES)]
    control_mean = np.mean(np.stack([vectors[condition] for condition in controls], axis=0), axis=0)
    head_contrast = bootstrap_mean_ci(vectors[CANDIDATE] - control_mean, seed, resamples)
    strongest_control = max(controls, key=lambda condition: summaries[condition]["net_gain"])
    strongest_contrast = bootstrap_mean_ci(
        vectors[CANDIDATE] - vectors[strongest_control], seed + 2, resamples
    )
    semantic_contrast = bootstrap_mean_ci(vectors[CANDIDATE] - vectors[OPPOSITE], seed + 1, resamples)
    matched = summaries[CANDIDATE]
    endpoints = {
        "amplified_rescue_replication": bool(
            matched["net_gain"] >= 0.10
            and matched["regressions"] <= 2
            and matched["sign_test"]["one_sided_p"] < 0.05
        ),
        "same_strength_head_specificity": bool(
            head_contrast["mean"] >= 0.05 and head_contrast["ci_low"] > 0
        ),
        "same_strength_semantic_specificity": bool(
            semantic_contrast["mean"] >= 0.05 and semantic_contrast["ci_low"] > 0
        ),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "paired_attribute_behavior": paired_attribute_behavior(
            transient_predictions, persistent_predictions
        ),
        "condition_summaries": summaries,
        "head_specificity": {
            "candidate": CANDIDATE,
            "controls": controls,
            "candidate_minus_control_mean": head_contrast,
            "strongest_control": strongest_control,
            "strongest_control_summary": summaries[strongest_control],
            "candidate_minus_strongest_control": strongest_contrast,
        },
        "semantic_specificity": {
            "matched": CANDIDATE,
            "opposite": OPPOSITE,
            "matched_minus_opposite": semantic_contrast,
        },
        "secondary_same_selection": summaries[SAME],
        "interpretation_guardrails": {
            "no_control_matches_candidate": bool(
                summaries[strongest_control]["net_gain"] < summaries[CANDIDATE]["net_gain"]
            ),
            "single_head_specificity_supported": bool(
                endpoints["same_strength_head_specificity"]
                and summaries[strongest_control]["net_gain"] < summaries[CANDIDATE]["net_gain"]
            ),
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["paired_attribute_behavior"]
    summaries = result["condition_summaries"]
    matched = summaries[CANDIDATE]
    head = result["head_specificity"]["candidate_minus_control_mean"]
    semantic = result["semantic_specificity"]["matched_minus_opposite"]
    strongest_name = result["head_specificity"]["strongest_control"]
    strongest = result["head_specificity"]["strongest_control_summary"]
    strongest_contrast = result["head_specificity"]["candidate_minus_strongest_control"]
    lines = [
        "# H1.10 Held-Out Amplified Rescue Confirmation",
        "",
        "## Independent-Seed Behavior",
        "",
        f"- Attribute: `{behavior['transient_correct']}/{behavior['n']} -> {behavior['persistent_correct']}/{behavior['n']}`.",
        f"- Persistent-only={behavior['persistent_only']}, transient-only={behavior['transient_only']}, two-sided exact p={behavior['sign_test']['two_sided_p']:.6g}.",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Amplified rescue replication | {result['endpoints']['amplified_rescue_replication']} | repairs={matched['repairs']}, regressions={matched['regressions']}, net={matched['net_gain']:.4f}, one-sided p={matched['sign_test']['one_sided_p']:.6g} | n/a |",
        f"| Same-strength head specificity | {result['endpoints']['same_strength_head_specificity']} | {head['mean']:.6f} | [{head['ci_low']:.6f}, {head['ci_high']:.6f}] |",
        f"| Same-strength semantic specificity | {result['endpoints']['same_strength_semantic_specificity']} | {semantic['mean']:.6f} | [{semantic['ci_low']:.6f}, {semantic['ci_high']:.6f}] |",
        f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
        "",
        "## Generation Outcomes",
        "",
        "| Condition | Accuracy | Repairs | Regressions | Net gain | Parsed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ordered = [CANDIDATE, SAME, OPPOSITE, "candidate_matched_a1"]
    ordered.extend(sorted(condition for condition in summaries if condition.startswith(CONTROL_PREFIXES)))
    for condition in ordered:
        item = summaries[condition]
        lines.append(
            f"| {condition} | {item['patched_correct']}/{item['n']} | {item['repairs']} | {item['regressions']} | {item['net_gain']:.4f} | {item['parsed_rate']:.3f} |"
        )
    lines.extend(["", "## Answer-Bias Audit", ""])
    for condition in [CANDIDATE, SAME, OPPOSITE, "candidate_matched_a1"]:
        lines.append(
            f"- `{condition}`: {json.dumps(summaries[condition]['patched_answer_counts'], sort_keys=True)}"
        )
    lines.extend(
        [
            "",
            "## Strongest-Control Guardrail",
            "",
            f"- Strongest individual control: `{strongest_name}`, repairs={strongest['repairs']}, regressions={strongest['regressions']}, net={strongest['net_gain']:.4f}.",
            f"- Candidate minus strongest control: {strongest_contrast['mean']:.6f}, CI=[{strongest_contrast['ci_low']:.6f}, {strongest_contrast['ci_high']:.6f}].",
            f"- Single-head specificity supported: `{result['interpretation_guardrails']['single_head_specificity_supported']}`.",
        ]
    )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "H1.9 is excluded from all confirmatory statistics. Every head and donor specificity comparison uses alpha=4 on the independent seed.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--transient-predictions", type=Path, required=True)
    parser.add_argument("--persistent-predictions", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.input),
        load_jsonl(args.transient_predictions),
        load_jsonl(args.persistent_predictions),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
