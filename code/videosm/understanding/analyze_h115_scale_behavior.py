#!/usr/bin/env python3
"""Analyze preregistered Qwen3-VL cross-scale temporal-binding behavior."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import exact_sign_test
from analyze_paired_cma import bootstrap_mean_ci


TASKS = ("spatial_tracking", "attribute_tracking")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _answer(row: dict[str, Any]) -> str | None:
    value = row.get("parsed_answer")
    return None if value is None else str(value).strip().lower()


def _correct(row: dict[str, Any]) -> bool:
    answer = _answer(row)
    return answer is not None and answer == str(row["expected_answer"]).strip().lower()


def _task_map(rows: list[dict[str, Any]], task: str) -> dict[str, dict[str, Any]]:
    selected = {str(row["group_id"]): row for row in rows if row.get("task_type") == task}
    if len(selected) != sum(row.get("task_type") == task for row in rows):
        raise ValueError(f"Duplicate group IDs for {task}")
    return selected


def paired_model_summary(
    transient: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    expected_n: int = 48,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for task in TASKS:
        left = _task_map(transient, task)
        right = _task_map(persistent, task)
        group_ids = sorted(set(left) & set(right))
        if set(left) != set(right) or len(group_ids) != expected_n:
            raise ValueError(
                f"Behavior arms must contain the same {expected_n} {task} groups"
            )
        transient_ok = np.array([_correct(left[x]) for x in group_ids], dtype=bool)
        persistent_ok = np.array([_correct(right[x]) for x in group_ids], dtype=bool)
        persistent_only = int(np.sum(~transient_ok & persistent_ok))
        transient_only = int(np.sum(transient_ok & ~persistent_ok))
        transient_parsed = [_answer(left[x]) for x in group_ids]
        persistent_parsed = [_answer(right[x]) for x in group_ids]
        result[task] = {
            "n": len(group_ids),
            "transient_correct": int(transient_ok.sum()),
            "persistent_correct": int(persistent_ok.sum()),
            "transient_accuracy": float(transient_ok.mean()),
            "persistent_accuracy": float(persistent_ok.mean()),
            "accuracy_delta": float((persistent_ok.astype(int) - transient_ok.astype(int)).mean()),
            "persistent_only": persistent_only,
            "transient_only": transient_only,
            "sign_test": exact_sign_test(persistent_only, transient_only),
            "transient_parse_rate": sum(x is not None for x in transient_parsed) / len(group_ids),
            "persistent_parse_rate": sum(x is not None for x in persistent_parsed) / len(group_ids),
            "transient_answer_counts": dict(sorted(Counter(str(x) for x in transient_parsed).items())),
            "persistent_answer_counts": dict(sorted(Counter(str(x) for x in persistent_parsed).items())),
        }
    attribute = result["attribute_tracking"]
    gates = {
        "persistent_attribute_accuracy_ge_70pct": attribute["persistent_accuracy"] >= 0.70,
        "attribute_gain_ge_15pt": attribute["accuracy_delta"] >= 0.15,
        "paired_two_sided_p_lt_005": attribute["sign_test"]["two_sided_p"] < 0.05,
        "attribute_parse_rates_ge_95pct": min(
            attribute["transient_parse_rate"], attribute["persistent_parse_rate"]
        ) >= 0.95,
    }
    gates["all_behavior_gates"] = all(gates.values())
    result["gates"] = gates
    if gates["all_behavior_gates"]:
        result["limitation_classification"] = "qualified_for_residual_handoff"
    else:
        failed = []
        if not gates["persistent_attribute_accuracy_ge_70pct"]:
            failed.append("low_persistent_ceiling")
        if not gates["attribute_gain_ge_15pt"]:
            failed.append("insufficient_or_negative_paired_gain")
        if not gates["attribute_parse_rates_ge_95pct"]:
            failed.append("invalid_parse_coverage")
        result["limitation_classification"] = "+".join(failed)
    return result


def _attribute_change(
    transient: list[dict[str, Any]], persistent: list[dict[str, Any]]
) -> tuple[list[str], np.ndarray]:
    left = _task_map(transient, "attribute_tracking")
    right = _task_map(persistent, "attribute_tracking")
    if set(left) != set(right):
        raise ValueError("Attribute groups differ between arms")
    group_ids = sorted(left)
    change = np.array(
        [int(_correct(right[x])) - int(_correct(left[x])) for x in group_ids],
        dtype=np.float64,
    )
    return group_ids, change


def analyze(
    model_rows: dict[str, dict[str, list[dict[str, Any]]]], seed: int, resamples: int
) -> dict[str, Any]:
    expected = {"qwen3_vl_2b_instruct", "qwen3_vl_32b_instruct"}
    if set(model_rows) != expected:
        raise ValueError(f"Expected exactly {sorted(expected)}")
    summaries = {
        model: paired_model_summary(arms["transient"], arms["persistent"])
        for model, arms in model_rows.items()
    }
    ids_2b, change_2b = _attribute_change(
        model_rows["qwen3_vl_2b_instruct"]["transient"],
        model_rows["qwen3_vl_2b_instruct"]["persistent"],
    )
    ids_32b, change_32b = _attribute_change(
        model_rows["qwen3_vl_32b_instruct"]["transient"],
        model_rows["qwen3_vl_32b_instruct"]["persistent"],
    )
    if ids_2b != ids_32b:
        raise ValueError("Cross-scale analysis requires identical group IDs")
    interaction = bootstrap_mean_ci(change_32b - change_2b, seed, resamples)
    return {
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "models": summaries,
        "scale_interaction_32b_minus_2b": interaction,
        "endpoints": {
            "behavioral_scale_interaction_positive": interaction["mean"] > 0,
            "behavioral_scale_interaction_ci_excludes_zero": interaction["ci_low"] > 0,
            "qwen3_32b_pointer_use_gate": summaries["qwen3_vl_32b_instruct"]["gates"][
                "all_behavior_gates"
            ],
            "qwen3_2b_pointer_use_gate": summaries["qwen3_vl_2b_instruct"]["gates"][
                "all_behavior_gates"
            ],
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# H1.15 Qwen3-VL Cross-Scale Behavior",
        "",
        "## Paired Attribute Result",
        "",
        "| Model | Transient | Persistent | Delta | Persistent-only | Transient-only | Two-sided p | Parse T/P | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ["qwen3_vl_2b_instruct", "qwen3_vl_32b_instruct"]:
        summary = result["models"][model]
        item = summary["attribute_tracking"]
        lines.append(
            f"| {model} | {item['transient_correct']}/{item['n']} | {item['persistent_correct']}/{item['n']} | {item['accuracy_delta']:.4f} | {item['persistent_only']} | {item['transient_only']} | {item['sign_test']['two_sided_p']:.6g} | {item['transient_parse_rate']:.3f}/{item['persistent_parse_rate']:.3f} | {summary['gates']['all_behavior_gates']} |"
        )
    interaction = result["scale_interaction_32b_minus_2b"]
    lines.extend(
        [
            "",
            "## Cross-Scale Interaction",
            "",
            f"- `(32B persistent-transient) - (2B persistent-transient)` = `{interaction['mean']:.6f}`, 95% paired-bootstrap CI `[{interaction['ci_low']:.6f}, {interaction['ci_high']:.6f}]`.",
            f"- CI excludes zero: `{result['endpoints']['behavioral_scale_interaction_ci_excludes_zero']}`.",
            "",
            "## Spatial and Bias Audits",
            "",
        ]
    )
    for model in ["qwen3_vl_2b_instruct", "qwen3_vl_32b_instruct"]:
        summary = result["models"][model]
        spatial = summary["spatial_tracking"]
        attribute = summary["attribute_tracking"]
        lines.extend(
            [
                f"### {model}",
                "",
                f"- Spatial: `{spatial['transient_correct']}/{spatial['n']} -> {spatial['persistent_correct']}/{spatial['n']}`.",
                f"- Attribute predictions, transient: `{json.dumps(attribute['transient_answer_counts'], sort_keys=True)}`.",
                f"- Attribute predictions, persistent: `{json.dumps(attribute['persistent_answer_counts'], sort_keys=True)}`.",
                f"- Classification: `{summary['limitation_classification']}`.",
                "",
            ]
        )
    lines.extend(
        [
            "## Guardrail",
            "",
            "Only models passing all four preregistered behavior gates qualify for residual-locus interventions. A valid-parse gate failure is reported as a scale result, not as evidence that a residual handoff is absent.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for size in ("2b", "32b"):
        for arm in ("transient", "persistent"):
            parser.add_argument(f"--{size}-{arm}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = {
        "qwen3_vl_2b_instruct": {
            "transient": load_jsonl(args.__dict__["2b_transient"]),
            "persistent": load_jsonl(args.__dict__["2b_persistent"]),
        },
        "qwen3_vl_32b_instruct": {
            "transient": load_jsonl(args.__dict__["32b_transient"]),
            "persistent": load_jsonl(args.__dict__["32b_persistent"]),
        },
    }
    result = analyze(rows, args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
