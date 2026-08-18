#!/usr/bin/env python3
"""Analyze H5.3 independent natural-video handoff and coherence confirmation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS
from probe_h53_independent_handoff_coherence import LAYERS, MECHANISM_LAYERS, N


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze(probe: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
    if probe.get("profile") != "h53_independent_handoff_coherence":
        raise ValueError("Unexpected H5.3 probe profile")
    if probe.get("failures"):
        raise ValueError(f"H5.3 probe failures are present: {probe['failures']}")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.3 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N or int(probe.get("num_overlap_excluded", -1)) != 0:
        raise ValueError("H5.3 independence audit failed")
    if list(probe.get("layers", [])) != LAYERS or list(probe.get("mechanism_layers", [])) != MECHANISM_LAYERS:
        raise ValueError("H5.3 layer grid differs from the frozen protocol")
    if probe.get("surface") != "decoder_layer_input_residual" or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("H5.3 intervention surface or alpha is invalid")
    baseline_lookup = {str(row["qa_id"]): row for row in probe["baseline_rows"]}
    if len(baseline_lookup) != N:
        raise ValueError("H5.3 baseline grid is incomplete or duplicated")
    stratum_counts = Counter(
        (str(row["question_type"]), str(row["dimension"])) for row in baseline_lookup.values()
    )
    expected_strata = {(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS}
    if set(stratum_counts) != expected_strata or set(stratum_counts.values()) != {10}:
        raise ValueError("H5.3 format/dimension balance audit failed")

    qa_ids = sorted(baseline_lookup)
    sensitive_ids = [qa_id for qa_id in qa_ids if baseline_lookup[qa_id]["reversal_sensitive"]]
    sensitive_rows = [baseline_lookup[qa_id] for qa_id in sensitive_ids]
    expected_conditions = {condition(3, "video_and_downstream")}
    expected_conditions |= {
        condition(layer, region)
        for layer in MECHANISM_LAYERS
        for region in ("video_all", "post_video_text", "video_and_downstream")
    }
    lookup = {(str(row["qa_id"]), str(row["condition"])): row for row in probe["rows"]}
    if set(lookup) != {
        (qa_id, name) for qa_id in sensitive_ids for name in expected_conditions
    }:
        raise ValueError("H5.3 sensitive intervention grid is incomplete or duplicated")
    hook_valid = all(int(row.get("hook_patches", 0)) == 1 for row in probe["rows"])
    layout_valid = all(
        bool(row["layout_equal"]) and bool(row["shape_equal"]) for row in probe["rows"]
    ) and all(
        bool(row["layout_equal"]) and bool(row["shape_equal"])
        for row in baseline_lookup.values()
    )
    patched_parse = _rate([bool(row["patched_parsed"]) for row in probe["rows"]])
    original_parse = _rate([bool(row["original_parsed"]) for row in baseline_lookup.values()])
    reversed_parse = _rate([bool(row["reversed_parsed"]) for row in baseline_lookup.values()])
    sensitive_dimensions = sorted({str(row["dimension"]) for row in sensitive_rows})
    sensitive_formats = sorted({str(row["question_type"]) for row in sensitive_rows})
    execution_gates = {
        "baseline_completion_and_parse": bool(original_parse >= 0.95 and reversed_parse >= 0.95),
        "reversal_sensitive_n_ge_20": len(sensitive_ids) >= 20,
        "reversal_sensitive_breadth": bool(
            len(sensitive_dimensions) >= 4 and set(sensitive_formats) == {"binary", "mc"}
        ),
        "unique_and_independent_videos": True,
        "intervention_integrity": bool(hook_valid and layout_valid and patched_parse >= 0.95),
    }
    execution_gates["all_execution_gates"] = all(execution_gates.values())

    vectors: dict[str, np.ndarray] = {}
    condition_rates: dict[str, dict[str, float]] = {}
    for offset, name in enumerate(sorted(expected_conditions)):
        rows = [lookup[(qa_id, name)] for qa_id in sensitive_ids]
        vector = np.array(
            [int(row["matches_original_reference"]) for row in rows], dtype=np.float64
        )
        vectors[name] = vector
        condition_rates[name] = {
            "original_reference_agreement": float(vector.mean()) if len(vector) else 0.0,
            "agreement_ci": bootstrap_mean_ci(vector, seed + offset, resamples),
            "parse_rate": _rate([bool(row["patched_parsed"]) for row in rows]),
            "invalid_count": sum(not bool(row["patched_parsed"]) for row in rows),
        }

    dominance_vectors = {
        layer: vectors[condition(layer, "video_all")]
        - vectors[condition(layer, "post_video_text")]
        for layer in MECHANISM_LAYERS
    }
    dominance = {
        str(layer): bootstrap_mean_ci(dominance_vectors[layer], seed + 100 + layer, resamples)
        for layer in MECHANISM_LAYERS
    }
    l40_video = dominance["40"]
    l48_text = bootstrap_mean_ci(-dominance_vectors[48], seed + 200, resamples)
    switch = bootstrap_mean_ci(
        dominance_vectors[40] - dominance_vectors[48], seed + 201, resamples
    )
    joint_names = [condition(layer, "video_and_downstream") for layer in LAYERS]
    joint_reachability = all(
        condition_rates[name]["original_reference_agreement"] >= 0.95
        and condition_rates[name]["parse_rate"] >= 0.95
        for name in joint_names
    )
    handoff_endpoints = {
        "architecture_valid_joint_reachability": joint_reachability,
        "l40_video_dominance": bool(l40_video["mean"] >= 0.20 and l40_video["ci_low"] > 0),
        "l48_text_dominance": bool(l48_text["mean"] >= 0.20 and l48_text["ci_low"] > 0),
        "l40_to_l48_switch": bool(switch["mean"] >= 0.60 and switch["ci_low"] > 0),
    }
    handoff_endpoints["all_confirmatory"] = bool(
        execution_gates["all_execution_gates"] and all(handoff_endpoints.values())
    )
    hybrid_l44 = bool(abs(dominance["44"]["mean"]) <= 0.20)

    v44 = vectors[condition(44, "video_all")]
    t44 = vectors[condition(44, "post_video_text")]
    j44 = vectors[condition(44, "video_and_downstream")]
    best_partial = np.maximum(v44, t44)
    incompatible_indices = np.flatnonzero((best_partial == 0) & (j44 == 1))
    incompatible_ids = [sensitive_ids[index] for index in incompatible_indices]
    incompatible_rows = [baseline_lookup[qa_id] for qa_id in incompatible_ids]
    coherence_gain = bootstrap_mean_ci(j44 - best_partial, seed + 300, resamples)
    activation = bool(
        len(incompatible_ids) >= 5
        and len({str(row["dimension"]) for row in incompatible_rows}) >= 3
        and {str(row["question_type"]) for row in incompatible_rows} == {"binary", "mc"}
    )
    coherence_endpoints = {
        "mechanism_activation": activation,
        "coherence_restoration": bool(
            coherence_gain["mean"] >= 0.10 and coherence_gain["ci_low"] > 0
        ),
        "l44_joint_reachability": bool(
            condition_rates[condition(44, "video_and_downstream")][
                "original_reference_agreement"
            ]
            >= 0.95
            and condition_rates[condition(44, "video_and_downstream")]["parse_rate"] >= 0.95
        ),
    }
    coherence_endpoints["all_confirmatory"] = bool(
        execution_gates["all_execution_gates"] and all(coherence_endpoints.values())
    )

    original_correct = np.array(
        [int(baseline_lookup[qa_id]["original_correct"]) for qa_id in qa_ids], dtype=np.float64
    )
    reversed_correct = np.array(
        [
            int(baseline_lookup[qa_id]["reversed_correct_on_original_label"])
            for qa_id in qa_ids
        ],
        dtype=np.float64,
    )
    sensitivity = np.array(
        [int(baseline_lookup[qa_id]["reversal_sensitive"]) for qa_id in qa_ids],
        dtype=np.float64,
    )
    transitions = Counter(
        (
            bool(baseline_lookup[qa_id]["original_correct"]),
            bool(baseline_lookup[qa_id]["reversed_correct_on_original_label"]),
        )
        for qa_id in sensitive_ids
    )
    slice_groups: dict[str, list[str]] = defaultdict(list)
    for qa_id in sensitive_ids:
        row = baseline_lookup[qa_id]
        slice_groups[f"format:{row['question_type']}"].append(qa_id)
        slice_groups[f"dimension:{row['dimension']}"].append(qa_id)
    by_slice = {}
    for name, ids in sorted(slice_groups.items()):
        indices = [sensitive_ids.index(qa_id) for qa_id in ids]
        by_slice[name] = {
            "n": len(ids),
            "l40_video_minus_text": float(dominance_vectors[40][indices].mean()),
            "l44_video_minus_text": float(dominance_vectors[44][indices].mean()),
            "l48_video_minus_text": float(dominance_vectors[48][indices].mean()),
            "l44_joint_minus_best_partial": float((j44 - best_partial)[indices].mean()),
        }
    return {
        "num_groups": N,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "execution_gates": execution_gates,
        "behavior": {
            "original_parse_rate": original_parse,
            "reversed_parse_rate": reversed_parse,
            "original_accuracy": float(original_correct.mean()),
            "reversed_accuracy_on_original_label": float(reversed_correct.mean()),
            "paired_accuracy_change_reversed_minus_original": bootstrap_mean_ci(
                reversed_correct - original_correct, seed + 400, resamples
            ),
            "answer_instability": bootstrap_mean_ci(sensitivity, seed + 401, resamples),
            "sensitive_correctness_transitions": {
                "correct_to_wrong": int(transitions[(True, False)]),
                "wrong_to_correct": int(transitions[(False, True)]),
                "wrong_to_wrong": int(transitions[(False, False)]),
                "correct_to_correct": int(transitions[(True, True)]),
            },
        },
        "reversal_sensitive": {
            "n": len(sensitive_ids),
            "qa_ids": sensitive_ids,
            "dimensions": sensitive_dimensions,
            "formats": sensitive_formats,
        },
        "condition_rates": condition_rates,
        "dominance": dominance,
        "handoff_contrasts": {
            "l40_video_minus_text": l40_video,
            "l48_text_minus_video": l48_text,
            "l40_to_l48_switch": switch,
        },
        "handoff_endpoints": handoff_endpoints,
        "secondary_l44_hybrid": hybrid_l44,
        "coherence": {
            "joint_minus_best_partial": coherence_gain,
            "best_partial_agreement": float(best_partial.mean()) if len(best_partial) else 0.0,
            "joint_agreement": float(j44.mean()) if len(j44) else 0.0,
            "num_incompatible_resolved": len(incompatible_ids),
            "qa_ids": incompatible_ids,
            "dimensions": sorted({str(row["dimension"]) for row in incompatible_rows}),
            "formats": sorted({str(row["question_type"]) for row in incompatible_rows}),
        },
        "coherence_endpoints": coherence_endpoints,
        "exploratory_by_slice": by_slice,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.3 Independent Natural-Video Handoff and Coherence",
        "",
        "## Execution",
        "",
        f"- New unique videos: `{result['num_groups']}`; reversal-sensitive: `{sensitive['n']}`.",
        f"- Sensitive breadth: `{len(sensitive['dimensions'])}` dimensions, formats `{sensitive['formats']}`.",
        f"- All execution gates: `{result['execution_gates']['all_execution_gates']}`.",
        f"- Original/reversed accuracy: `{behavior['original_accuracy']:.3f}/{behavior['reversed_accuracy_on_original_label']:.3f}`; instability `{behavior['answer_instability']['mean']:.3f}`.",
        "",
        "## Handoff Confirmation",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Architecture-valid joint reachability | {result['handoff_endpoints']['architecture_valid_joint_reachability']} | n/a | n/a |",
    ]
    for endpoint, label, key in [
        ("l40_video_dominance", "L40 video dominance", "l40_video_minus_text"),
        ("l48_text_dominance", "L48 text dominance", "l48_text_minus_video"),
        ("l40_to_l48_switch", "L40-to-L48 switch", "l40_to_l48_switch"),
    ]:
        item = result["handoff_contrasts"][key]
        lines.append(
            f"| {label} | {result['handoff_endpoints'][endpoint]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| All primary handoff endpoints | {result['handoff_endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            f"- Secondary L44 hybrid endpoint: `{result['secondary_l44_hybrid']}`; dominance `{result['dominance']['44']['mean']:.6f}`.",
            "",
            "## L44 Coherence Confirmation",
            "",
            f"- Resolved incompatible groups: `{result['coherence']['num_incompatible_resolved']}` across `{len(result['coherence']['dimensions'])}` dimensions and formats `{result['coherence']['formats']}`.",
            f"- Joint-minus-best-partial: `{result['coherence']['joint_minus_best_partial']['mean']:.6f}`, CI `[{result['coherence']['joint_minus_best_partial']['ci_low']:.6f}, {result['coherence']['joint_minus_best_partial']['ci_high']:.6f}]`.",
            f"- Endpoints: `{result['coherence_endpoints']}`.",
            "",
            "## Condition Rates",
            "",
            "| Condition | Original-answer agreement | Parse |",
            "|---|---:|---:|",
        ]
    )
    for name, item in sorted(result["condition_rates"].items()):
        lines.append(
            f"| {name} | {item['original_reference_agreement']:.4f} | {item['parse_rate']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260925)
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
