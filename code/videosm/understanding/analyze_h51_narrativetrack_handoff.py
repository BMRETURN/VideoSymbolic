#!/usr/bin/env python3
"""Analyze H5.1 real-video residual handoff transfer."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


N = 100
LAYERS = [48, 52]
REGIONS = ["video_all", "post_video_text", "video_and_downstream"]


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze(probe: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
    if probe.get("profile") != "h51_narrativetrack_real_handoff":
        raise ValueError("Unexpected H5.1 probe profile")
    if probe.get("failures"):
        raise ValueError(f"H5.1 probe failures are present: {probe['failures']}")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.1 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N:
        raise ValueError("H5.1 requires one unique video per group")
    if list(probe.get("layers", [])) != LAYERS or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("Probe does not match the frozen layer/alpha design")
    if any(int(row.get("hook_patches", 0)) != 1 for row in probe["rows"]):
        raise ValueError("A residual hook did not patch exactly once")

    expected_conditions = {
        condition(layer, region) for layer in LAYERS for region in REGIONS
    }
    lookup = {
        (str(row["qa_id"]), str(row["condition"])): row for row in probe["rows"]
    }
    qa_ids = sorted({key[0] for key in lookup})
    if len(qa_ids) != N or set(lookup) != {
        (qa_id, name) for qa_id in qa_ids for name in expected_conditions
    }:
        raise ValueError("H5.1 condition grid is incomplete or duplicated")
    baseline_rows = [lookup[(qa_id, condition(48, "video_all"))] for qa_id in qa_ids]
    stratum_counts = Counter(
        (str(row["question_type"]), str(row["dimension"])) for row in baseline_rows
    )
    if len(stratum_counts) != 10 or set(stratum_counts.values()) != {10}:
        raise ValueError("H5.1 format/dimension balance audit failed")

    original_parse = _rate([bool(row["original_parsed"]) for row in baseline_rows])
    reversed_parse = _rate([bool(row["reversed_parsed"]) for row in baseline_rows])
    sensitive_ids = [qa_id for qa_id in qa_ids if lookup[(qa_id, condition(48, "video_all"))]["reversal_sensitive"]]
    sensitive_rows = [lookup[(qa_id, condition(48, "video_all"))] for qa_id in sensitive_ids]
    sensitive_dimensions = sorted({str(row["dimension"]) for row in sensitive_rows})
    sensitive_formats = sorted({str(row["question_type"]) for row in sensitive_rows})
    layout_valid = all(bool(row["layout_equal"]) for row in probe["rows"])
    execution_gates = {
        "baseline_completion_and_parse": bool(
            original_parse >= 0.95 and reversed_parse >= 0.95
        ),
        "reversal_sensitive_n_ge_20": len(sensitive_ids) >= 20,
        "reversal_sensitive_breadth": bool(
            len(sensitive_dimensions) >= 4 and set(sensitive_formats) == {"binary", "mc"}
        ),
        "layout_and_hook_integrity": layout_valid,
    }
    execution_gates["all_execution_gates"] = all(execution_gates.values())

    vectors: dict[str, np.ndarray] = {}
    condition_rates: dict[str, dict[str, float]] = {}
    for name in sorted(expected_conditions):
        rows = [lookup[(qa_id, name)] for qa_id in sensitive_ids]
        vectors[name] = np.array(
            [int(row["matches_original_reference"]) for row in rows], dtype=np.float64
        )
        condition_rates[name] = {
            "original_reference_agreement": float(vectors[name].mean()) if rows else 0.0,
            "parse_rate": _rate([bool(row["patched_parsed"]) for row in rows]),
            "invalid_count": sum(not bool(row["patched_parsed"]) for row in rows),
        }

    v48 = condition(48, "video_all")
    t48 = condition(48, "post_video_text")
    j48 = condition(48, "video_and_downstream")
    v52 = condition(52, "video_all")
    t52 = condition(52, "post_video_text")
    j52 = condition(52, "video_and_downstream")
    d48 = vectors[v48] - vectors[t48]
    d52 = vectors[v52] - vectors[t52]
    l48_video = bootstrap_mean_ci(d48, seed, resamples) if len(d48) else {"mean": 0, "ci_low": 0, "ci_high": 0}
    l52_text = bootstrap_mean_ci(-d52, seed + 1, resamples) if len(d52) else {"mean": 0, "ci_low": 0, "ci_high": 0}
    crossover = bootstrap_mean_ci(d48 - d52, seed + 2, resamples) if len(d48) else {"mean": 0, "ci_low": 0, "ci_high": 0}
    joint_reachability = bool(
        all(
            condition_rates[name]["original_reference_agreement"] >= 0.95
            and condition_rates[name]["parse_rate"] >= 0.95
            for name in [j48, j52]
        )
    )
    prefix_max_abs = max(float(row["prefix_max_abs_diff"]) for row in baseline_rows)
    partition_valid = all(
        int(row["prefix_positions"]) + int(row["joint_positions"])
        == int(row["sequence_length"])
        for row in baseline_rows
    )
    endpoints = {
        "joint_reachability": joint_reachability,
        "l48_video_dominance": bool(l48_video["mean"] >= 0.15 and l48_video["ci_low"] > 0),
        "l52_text_dominance": bool(l52_text["mean"] >= 0.15 and l52_text["ci_low"] > 0),
        "cross_layer_handoff": bool(crossover["mean"] >= 0.30 and crossover["ci_low"] > 0),
        "prefix_layout_audit": bool(prefix_max_abs <= 1e-6 and partition_valid),
    }
    endpoints["all_confirmatory"] = bool(
        execution_gates["all_execution_gates"] and all(endpoints.values())
    )

    original_correct = [bool(row["original_correct"]) for row in baseline_rows]
    reversed_correct = [bool(row["reversed_correct_on_original_label"]) for row in baseline_rows]
    original_correct_array = np.array(original_correct, dtype=np.float64)
    reversed_correct_array = np.array(reversed_correct, dtype=np.float64)
    sensitivity_array = np.array(
        [bool(row["reversal_sensitive"]) for row in baseline_rows], dtype=np.float64
    )
    behavior_accuracy_change = bootstrap_mean_ci(
        reversed_correct_array - original_correct_array, seed + 3, resamples
    )
    answer_instability = bootstrap_mean_ci(sensitivity_array, seed + 4, resamples)
    transitions = Counter(
        (bool(row["original_correct"]), bool(row["reversed_correct_on_original_label"]))
        for row in sensitive_rows
    )
    partial_best_48 = np.maximum(vectors[v48], vectors[t48])
    exploratory_coherence_48 = bootstrap_mean_ci(
        vectors[j48] - partial_best_48, seed + 5, resamples
    )
    incompatible_48_ids = [
        sensitive_ids[index]
        for index in np.flatnonzero(partial_best_48 == 0)
    ]
    incompatible_48_rows = [lookup[(qa_id, v48)] for qa_id in incompatible_48_ids]
    by_slice: dict[str, dict[str, Any]] = {}
    slice_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_rows:
        slice_groups[f"format:{row['question_type']}"].append(row)
        slice_groups[f"dimension:{row['dimension']}"].append(row)
    for name, rows in sorted(slice_groups.items()):
        by_slice[name] = {
            "n": len(rows),
            "original_accuracy": _rate([bool(row["original_correct"]) for row in rows]),
            "reversed_accuracy_on_original_label": _rate(
                [bool(row["reversed_correct_on_original_label"]) for row in rows]
            ),
            "reversal_sensitive_rate": _rate([bool(row["reversal_sensitive"]) for row in rows]),
        }
    return {
        "num_groups": N,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "behavior": {
            "original_parse_rate": original_parse,
            "reversed_parse_rate": reversed_parse,
            "original_accuracy": _rate(original_correct),
            "reversed_accuracy_on_original_label": _rate(reversed_correct),
            "original_correct": sum(original_correct),
            "reversed_correct_on_original_label": sum(reversed_correct),
            "paired_accuracy_change_reversed_minus_original": behavior_accuracy_change,
            "answer_instability_rate": answer_instability,
            "sensitive_correctness_transitions": {
                "correct_to_wrong": int(transitions[(True, False)]),
                "wrong_to_correct": int(transitions[(False, True)]),
                "wrong_to_wrong": int(transitions[(False, False)]),
                "correct_to_correct": int(transitions[(True, True)]),
            },
            "original_answer_counts": dict(sorted(Counter(str(row["original_parsed"]) for row in baseline_rows).items())),
            "reversed_answer_counts": dict(sorted(Counter(str(row["reversed_parsed"]) for row in baseline_rows).items())),
            "by_slice": by_slice,
        },
        "reversal_sensitive": {
            "n": len(sensitive_ids),
            "dimensions": sensitive_dimensions,
            "formats": sensitive_formats,
            "qa_ids": sensitive_ids,
        },
        "execution_gates": execution_gates,
        "condition_rates": condition_rates,
        "contrasts": {
            "l48_video_minus_text": l48_video,
            "l52_text_minus_video": l52_text,
            "cross_layer_handoff": crossover,
        },
        "prefix_max_abs_diff": prefix_max_abs,
        "partition_valid": partition_valid,
        "exploratory_l48_coherence": {
            "joint_minus_best_partial": exploratory_coherence_48,
            "best_partial_agreement": float(partial_best_48.mean()) if len(partial_best_48) else 0.0,
            "joint_agreement": condition_rates[j48]["original_reference_agreement"],
            "num_incompatible_resolved": len(incompatible_48_ids),
            "dimensions": sorted({str(row["dimension"]) for row in incompatible_48_rows}),
            "formats": sorted({str(row["question_type"]) for row in incompatible_48_rows}),
            "qa_ids": incompatible_48_ids,
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.1 NarrativeTrack Real-Video Residual Handoff",
        "",
        "## Execution Gates",
        "",
        f"- Original/reversed parse: `{behavior['original_parse_rate']:.3f}/{behavior['reversed_parse_rate']:.3f}`.",
        f"- Reversal-sensitive: `{sensitive['n']}/100`; dimensions `{len(sensitive['dimensions'])}`; formats `{sensitive['formats']}`.",
        f"- All execution gates: `{result['execution_gates']['all_execution_gates']}`.",
        "",
        "## Behavior",
        "",
        f"- Original accuracy: `{behavior['original_correct']}/100`.",
        f"- Reversed accuracy on original labels: `{behavior['reversed_correct_on_original_label']}/100`.",
        f"- Answer instability: `{behavior['answer_instability_rate']['mean']:.3f}`; accuracy change `{behavior['paired_accuracy_change_reversed_minus_original']['mean']:.3f}`.",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Joint reachability | {result['endpoints']['joint_reachability']} | n/a | n/a |",
    ]
    for key, label, contrast in [
        ("l48_video_dominance", "L48 video dominance", "l48_video_minus_text"),
        ("l52_text_dominance", "L52 text dominance", "l52_text_minus_video"),
        ("cross_layer_handoff", "Cross-layer handoff", "cross_layer_handoff"),
    ]:
        item = result["contrasts"][contrast]
        lines.append(
            f"| {label} | {result['endpoints'][key]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| Prefix/layout audit | {result['endpoints']['prefix_layout_audit']} | max diff={result['prefix_max_abs_diff']:.3g} | n/a |",
            f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            "## Condition Rates on Reversal-Sensitive Groups",
            "",
            "| Condition | Original-answer agreement | Parse | Invalid |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, item in sorted(result["condition_rates"].items()):
        lines.append(
            f"| {name} | {item['original_reference_agreement']:.4f} | {item['parse_rate']:.4f} | {item['invalid_count']} |"
        )
    lines.extend(
        [
            "",
            "## Exploratory Coherence",
            "",
            f"- L48 joint-minus-best-partial: `{result['exploratory_l48_coherence']['joint_minus_best_partial']['mean']:.6f}`; CI `[{result['exploratory_l48_coherence']['joint_minus_best_partial']['ci_low']:.6f}, {result['exploratory_l48_coherence']['joint_minus_best_partial']['ci_high']:.6f}]`.",
            f"- Resolved incompatible groups: `{result['exploratory_l48_coherence']['num_incompatible_resolved']}` across `{len(result['exploratory_l48_coherence']['dimensions'])}` dimensions and formats `{result['exploratory_l48_coherence']['formats']}`.",
            "",
            "## Guardrail",
            "",
            "Reversed accuracy is measured against original labels only as a perturbation diagnostic. The confirmatory handoff claim requires all execution gates and all five endpoints.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260921)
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
