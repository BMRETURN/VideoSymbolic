#!/usr/bin/env python3
"""Analyze H1.12 reverse-transplant generation necessity."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import exact_sign_test, load_json
from analyze_paired_cma import bootstrap_mean_ci


H15 = "reverse_h15"
H23 = "reverse_h23"
JOINT = "reverse_joint_h15_h23"


def condition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    damages = sum(row["baseline_correct"] and (not row["patched_correct"]) for row in rows)
    repairs = sum((not row["baseline_correct"]) and row["patched_correct"] for row in rows)
    correct = sum(bool(row["patched_correct"]) for row in rows)
    parsed = sum(bool(row["patched_parsed"]) for row in rows)
    return {
        "n": len(rows),
        "baseline_correct": sum(bool(row["baseline_correct"]) for row in rows),
        "patched_correct": correct,
        "patched_accuracy": correct / len(rows),
        "parsed_rate": parsed / len(rows),
        "damages": damages,
        "repairs": repairs,
        "net_harm": (damages - repairs) / len(rows),
        "sign_test": exact_sign_test(damages, repairs),
        "patched_answer_counts": dict(Counter(row["patched_parsed"] or "<empty>" for row in rows)),
        "transitions": dict(
            sorted(
                Counter(
                    f"{row['baseline_parsed'] or '<empty>'}->{row['patched_parsed'] or '<empty>'}"
                    for row in rows
                ).items()
            )
        ),
    }


def analyze(result: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
    if result.get("direction") != "persistent_recipient_transient_donor":
        raise ValueError("Unexpected intervention direction")
    if result.get("failures"):
        raise ValueError(f"Necessity failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Necessity run is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A necessity hook did not patch exactly once")

    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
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
        summaries[condition] = condition_summary(rows)

    controls = [condition for condition in conditions if condition.startswith("control_")]
    control_mean = np.mean(np.stack([vectors[condition] for condition in controls]), axis=0)
    joint_specificity = bootstrap_mean_ci(vectors[JOINT] - control_mean, seed, resamples)
    strongest_single = max([H15, H23], key=lambda condition: summaries[condition]["net_harm"])
    joint_over_single = bootstrap_mean_ci(
        vectors[JOINT] - vectors[strongest_single], seed + 1, resamples
    )
    strongest_control = max(controls, key=lambda condition: summaries[condition]["net_harm"])
    endpoints = {
        "h15_necessity": bool(
            summaries[H15]["damages"] >= 5
            and summaries[H15]["repairs"] <= 1
            and summaries[H15]["sign_test"]["one_sided_p"] < 0.05
        ),
        "h23_necessity": bool(
            summaries[H23]["damages"] >= 5
            and summaries[H23]["repairs"] <= 1
            and summaries[H23]["sign_test"]["one_sided_p"] < 0.05
        ),
        "joint_necessity": bool(
            summaries[JOINT]["net_harm"] >= 0.15
            and summaries[JOINT]["damages"] >= 8
            and summaries[JOINT]["repairs"] <= 1
            and summaries[JOINT]["sign_test"]["one_sided_p"] < 0.01
        ),
        "joint_head_specificity": bool(joint_specificity["ci_low"] > 0),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    if all(summaries[condition]["net_harm"] == 0 for condition in [H15, H23, JOINT]):
        interaction = "no_detectable_necessity"
    elif joint_over_single["ci_low"] > 0:
        interaction = "synergistic"
    elif joint_over_single["ci_high"] <= 0:
        interaction = "redundant"
    else:
        interaction = "unresolved_overlap"
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "condition_summaries": summaries,
        "joint_head_specificity": {
            "controls": controls,
            "joint_minus_control_mean": joint_specificity,
            "strongest_control": strongest_control,
            "strongest_control_summary": summaries[strongest_control],
        },
        "interaction_audit": {
            "strongest_single": strongest_single,
            "joint_minus_strongest_single": joint_over_single,
            "classification": interaction,
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    summaries = result["condition_summaries"]
    specificity = result["joint_head_specificity"]["joint_minus_control_mean"]
    interaction = result["interaction_audit"]
    lines = [
        "# H1.12 Reverse-Transplant Generation Necessity",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
    ]
    for key, label, condition in [
        ("h15_necessity", "H15 necessity", H15),
        ("h23_necessity", "H23 necessity", H23),
        ("joint_necessity", "Joint necessity", JOINT),
    ]:
        item = summaries[condition]
        lines.append(
            f"| {label} | {result['endpoints'][key]} | damages={item['damages']}, repairs={item['repairs']}, net={item['net_harm']:.4f}, one-sided p={item['sign_test']['one_sided_p']:.6g} | n/a |"
        )
    lines.extend(
        [
            f"| Joint head specificity | {result['endpoints']['joint_head_specificity']} | {specificity['mean']:.6f} | [{specificity['ci_low']:.6f}, {specificity['ci_high']:.6f}] |",
            f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            "## Generation Outcomes",
            "",
            "| Condition | Accuracy | Damages | Repairs | Net harm | Parsed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in [H15, H23, JOINT, *sorted(c for c in summaries if c.startswith("control_"))]:
        item = summaries[condition]
        lines.append(
            f"| {condition} | {item['patched_correct']}/{item['n']} | {item['damages']} | {item['repairs']} | {item['net_harm']:.4f} | {item['parsed_rate']:.3f} |"
        )
    contrast = interaction["joint_minus_strongest_single"]
    lines.extend(
        [
            "",
            "## Interaction Audit",
            "",
            f"- Strongest single: `{interaction['strongest_single']}`.",
            f"- Joint minus strongest single: {contrast['mean']:.6f}, CI=[{contrast['ci_low']:.6f}, {contrast['ci_high']:.6f}].",
            f"- Classification: `{interaction['classification']}`.",
            "",
            "## Guardrail",
            "",
            "All interventions are direct alpha=1 replacements. Amplified steering is excluded from necessity claims.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260907)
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
