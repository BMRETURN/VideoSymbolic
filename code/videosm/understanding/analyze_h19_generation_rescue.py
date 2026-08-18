#!/usr/bin/env python3
"""Analyze pre-registered H1.9 generation-level rescue endpoints."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_paired_cma import bootstrap_mean_ci


CANDIDATE = "candidate_matched_a1"
OPPOSITE = "candidate_shuffled_opposite_a1"
SAME = "candidate_shuffled_same_a1"
CONTROL_PREFIXES = ("bottom_", "random_")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def exact_sign_test(repairs: int, regressions: int) -> dict[str, float | int]:
    n = repairs + regressions
    if n == 0:
        return {"discordant": 0, "one_sided_p": 1.0, "two_sided_p": 1.0}
    denom = 2**n
    upper = sum(math.comb(n, k) for k in range(repairs, n + 1)) / denom
    lower = sum(math.comb(n, k) for k in range(0, repairs + 1)) / denom
    return {
        "discordant": n,
        "one_sided_p": float(upper),
        "two_sided_p": float(min(1.0, 2.0 * min(upper, lower))),
    }


def condition_vectors(result: dict[str, Any]) -> tuple[list[str], dict[str, np.ndarray]]:
    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    conditions = sorted({str(row["condition"]) for row in result["rows"]})
    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in result["rows"]}
    vectors = {}
    for condition in conditions:
        missing = [group_id for group_id in group_ids if (group_id, condition) not in lookup]
        if missing:
            raise ValueError(f"Condition {condition} missing groups: {missing}")
        vectors[condition] = np.array(
            [
                int(lookup[(group_id, condition)]["patched_correct"])
                - int(lookup[(group_id, condition)]["baseline_correct"])
                for group_id in group_ids
            ],
            dtype=np.float64,
        )
    return group_ids, vectors


def condition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    repairs = sum((not row["baseline_correct"]) and row["patched_correct"] for row in rows)
    regressions = sum(row["baseline_correct"] and (not row["patched_correct"]) for row in rows)
    parsed = sum(bool(row["patched_parsed"]) for row in rows)
    correct = sum(bool(row["patched_correct"]) for row in rows)
    transitions = Counter(f"{row['baseline_parsed'] or '<empty>'}->{row['patched_parsed'] or '<empty>'}" for row in rows)
    return {
        "n": len(rows),
        "baseline_correct": sum(bool(row["baseline_correct"]) for row in rows),
        "patched_correct": correct,
        "patched_accuracy": correct / len(rows),
        "parsed_rate": parsed / len(rows),
        "repairs": repairs,
        "regressions": regressions,
        "net_gain": (repairs - regressions) / len(rows),
        "sign_test": exact_sign_test(repairs, regressions),
        "patched_answer_counts": dict(Counter(row["patched_parsed"] or "<empty>" for row in rows)),
        "transitions": dict(sorted(transitions.items())),
    }


def analyze(result: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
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
    semantic_contrast = bootstrap_mean_ci(vectors[CANDIDATE] - vectors[OPPOSITE], seed + 1, resamples)
    matched = summaries[CANDIDATE]
    endpoints = {
        "behavioral_rescue": bool(
            matched["repairs"] >= 5
            and matched["regressions"] <= 1
            and matched["sign_test"]["one_sided_p"] < 0.05
        ),
        "head_specificity": bool(head_contrast["ci_low"] > 0),
        "semantic_donor_specificity": bool(semantic_contrast["ci_low"] > 0),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "condition_summaries": summaries,
        "head_specificity": {
            "candidate": CANDIDATE,
            "controls": controls,
            "candidate_minus_control_mean": head_contrast,
        },
        "semantic_specificity": {
            "matched": CANDIDATE,
            "opposite": OPPOSITE,
            "matched_minus_opposite": semantic_contrast,
        },
        "secondary_same_selection": summaries[SAME],
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    summaries = result["condition_summaries"]
    matched = summaries[CANDIDATE]
    head = result["head_specificity"]["candidate_minus_control_mean"]
    semantic = result["semantic_specificity"]["matched_minus_opposite"]
    lines = [
        "# H1.9 Generation-Level Persistent-Pointer Rescue",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Behavioral rescue | {result['endpoints']['behavioral_rescue']} | repairs={matched['repairs']}, regressions={matched['regressions']}, one-sided p={matched['sign_test']['one_sided_p']:.6g} | n/a |",
        f"| Head specificity | {result['endpoints']['head_specificity']} | {head['mean']:.6f} | [{head['ci_low']:.6f}, {head['ci_high']:.6f}] |",
        f"| Semantic donor specificity | {result['endpoints']['semantic_donor_specificity']} | {semantic['mean']:.6f} | [{semantic['ci_low']:.6f}, {semantic['ci_high']:.6f}] |",
        f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
        "",
        "## Generation Outcomes",
        "",
        "| Condition | Accuracy | Repairs | Regressions | Net gain | Parsed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ordered = [CANDIDATE, SAME, OPPOSITE, "candidate_matched_a2", "candidate_matched_a4"]
    ordered.extend(sorted(condition for condition in summaries if condition.startswith(CONTROL_PREFIXES)))
    for condition in ordered:
        item = summaries[condition]
        lines.append(
            f"| {condition} | {item['patched_correct']}/{item['n']} | {item['repairs']} | {item['regressions']} | {item['net_gain']:.4f} | {item['parsed_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Answer-Bias Audit",
            "",
        ]
    )
    for condition in [CANDIDATE, SAME, OPPOSITE, "candidate_matched_a2", "candidate_matched_a4"]:
        lines.append(f"- `{condition}`: {json.dumps(summaries[condition]['patched_answer_counts'], sort_keys=True)}")
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "Only alpha=1 endpoints are confirmatory. Alpha=2 and alpha=4 are pre-specified exploratory dose probes.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260903)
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
