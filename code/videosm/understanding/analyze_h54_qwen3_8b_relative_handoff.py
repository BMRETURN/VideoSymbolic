#!/usr/bin/env python3
"""Analyze Qwen3-VL-8B relative-depth handoff and coherence transfer."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_h51_narrativetrack_handoff import DIMENSIONS, FORMATS
from probe_h54_qwen3_8b_relative_handoff import LAYERS, MECHANISM_LAYERS, N


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze(
    probe: dict[str, Any], h53_reference: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if probe.get("profile") != "h54_qwen3_8b_relative_handoff":
        raise ValueError("Unexpected H5.4 probe profile")
    if probe.get("model") != "qwen3_vl_8b_instruct" or probe.get("failures"):
        raise ValueError("Invalid H5.4 model or probe failures")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.4 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N:
        raise ValueError("H5.4 requires 100 unique videos")
    if list(probe.get("layers", [])) != LAYERS or list(probe.get("mechanism_layers", [])) != MECHANISM_LAYERS:
        raise ValueError("H5.4 layer grid differs from the frozen protocol")
    if probe.get("relative_depth_mapping") != {"22": 40, "25": 44, "27": 48}:
        raise ValueError("H5.4 relative-depth mapping is invalid")
    baseline_lookup = {str(row["qa_id"]): row for row in probe["baseline_rows"]}
    reference_lookup = {str(row["qa_id"]): row for row in h53_reference["baseline_rows"]}
    if len(baseline_lookup) != N or set(baseline_lookup) != set(reference_lookup):
        raise ValueError("H5.4/H5.3 baseline identities are incomplete")
    identity_keys = [
        "relative_video_path",
        "question_type",
        "dimension",
        "expected_answer",
        "answer_space",
        "prompt",
        "sampled_frame_hash",
    ]
    identity_valid = all(
        baseline_lookup[qa_id][key] == reference_lookup[qa_id][key]
        for qa_id in baseline_lookup
        for key in identity_keys
    )
    stratum_counts = Counter(
        (str(row["question_type"]), str(row["dimension"])) for row in baseline_lookup.values()
    )
    expected_strata = {(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS}
    if set(stratum_counts) != expected_strata or set(stratum_counts.values()) != {10}:
        raise ValueError("H5.4 stimulus balance audit failed")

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
        raise ValueError("H5.4 intervention grid is incomplete or duplicated")
    original_parse = _rate([bool(row["original_parsed"]) for row in baseline_lookup.values()])
    reversed_parse = _rate([bool(row["reversed_parsed"]) for row in baseline_lookup.values()])
    patched_parse = _rate([bool(row["patched_parsed"]) for row in probe["rows"]])
    sensitive_dimensions = sorted({str(row["dimension"]) for row in sensitive_rows})
    sensitive_formats = sorted({str(row["question_type"]) for row in sensitive_rows})
    hook_valid = all(int(row.get("hook_patches", 0)) == 1 for row in probe["rows"])
    layout_valid = all(
        bool(row["layout_equal"]) and bool(row["shape_equal"]) for row in probe["rows"]
    ) and all(
        bool(row["layout_equal"]) and bool(row["shape_equal"])
        for row in baseline_lookup.values()
    )
    execution_gates = {
        "baseline_completion_and_parse": bool(original_parse >= 0.95 and reversed_parse >= 0.95),
        "reversal_sensitive_n_ge_15": len(sensitive_ids) >= 15,
        "reversal_sensitive_breadth": bool(
            len(sensitive_dimensions) >= 4 and set(sensitive_formats) == {"binary", "mc"}
        ),
        "fixed_stimulus_identity": identity_valid,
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
    l22_video = dominance["22"]
    l27_text = bootstrap_mean_ci(-dominance_vectors[27], seed + 200, resamples)
    switch = bootstrap_mean_ci(
        dominance_vectors[22] - dominance_vectors[27], seed + 201, resamples
    )
    joint_names = [condition(layer, "video_and_downstream") for layer in LAYERS]
    joint_reachability = all(
        condition_rates[name]["original_reference_agreement"] >= 0.95
        and condition_rates[name]["parse_rate"] >= 0.95
        for name in joint_names
    )
    handoff_endpoints = {
        "joint_reachability": joint_reachability,
        "l22_video_dominance": bool(l22_video["mean"] >= 0.15 and l22_video["ci_low"] > 0),
        "l27_text_dominance": bool(l27_text["mean"] >= 0.15 and l27_text["ci_low"] > 0),
        "relative_depth_switch": bool(switch["mean"] >= 0.40 and switch["ci_low"] > 0),
    }
    handoff_endpoints["all_confirmatory"] = bool(
        execution_gates["all_execution_gates"] and all(handoff_endpoints.values())
    )

    v25 = vectors[condition(25, "video_all")]
    t25 = vectors[condition(25, "post_video_text")]
    j25 = vectors[condition(25, "video_and_downstream")]
    best_partial = np.maximum(v25, t25)
    incompatible_indices = np.flatnonzero((best_partial == 0) & (j25 == 1))
    incompatible_ids = [sensitive_ids[index] for index in incompatible_indices]
    incompatible_rows = [baseline_lookup[qa_id] for qa_id in incompatible_ids]
    coherence_gain = bootstrap_mean_ci(j25 - best_partial, seed + 300, resamples)
    coherence_endpoints = {
        "mechanism_activation": bool(
            len(incompatible_ids) >= 4
            and len({str(row["dimension"]) for row in incompatible_rows}) >= 3
            and {str(row["question_type"]) for row in incompatible_rows} == {"binary", "mc"}
        ),
        "coherence_restoration": bool(
            coherence_gain["mean"] >= 0.08 and coherence_gain["ci_low"] > 0
        ),
        "l25_joint_reachability": bool(
            condition_rates[condition(25, "video_and_downstream")][
                "original_reference_agreement"
            ]
            >= 0.95
            and condition_rates[condition(25, "video_and_downstream")]["parse_rate"] >= 0.95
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
    sensitivity_8b = np.array(
        [int(baseline_lookup[qa_id]["reversal_sensitive"]) for qa_id in qa_ids], dtype=np.float64
    )
    sensitivity_32b = np.array(
        [int(reference_lookup[qa_id]["reversal_sensitive"]) for qa_id in qa_ids], dtype=np.float64
    )
    sensitive_32b_ids = {qa_id for qa_id in qa_ids if reference_lookup[qa_id]["reversal_sensitive"]}
    shared_sensitive = set(sensitive_ids) & sensitive_32b_ids
    cross_model = {
        "shared_sensitive_n": len(shared_sensitive),
        "sensitive_union_n": len(set(sensitive_ids) | sensitive_32b_ids),
        "sensitive_jaccard": len(shared_sensitive) / len(set(sensitive_ids) | sensitive_32b_ids),
        "instability_8b_minus_32b": bootstrap_mean_ci(
            sensitivity_8b - sensitivity_32b, seed + 400, resamples
        ),
        "original_answer_agreement": _rate(
            [
                baseline_lookup[qa_id]["original_parsed"]
                == reference_lookup[qa_id]["original_parsed"]
                for qa_id in qa_ids
            ]
        ),
        "reversed_answer_agreement": _rate(
            [
                baseline_lookup[qa_id]["reversed_parsed"]
                == reference_lookup[qa_id]["reversed_parsed"]
                for qa_id in qa_ids
            ]
        ),
    }
    return {
        "num_groups": N,
        "model": "Qwen3-VL-8B-Instruct",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "execution_gates": execution_gates,
        "behavior": {
            "original_parse_rate": original_parse,
            "reversed_parse_rate": reversed_parse,
            "original_accuracy": float(original_correct.mean()),
            "reversed_accuracy_on_original_label": float(reversed_correct.mean()),
            "paired_accuracy_change_reversed_minus_original": bootstrap_mean_ci(
                reversed_correct - original_correct, seed + 401, resamples
            ),
            "answer_instability": bootstrap_mean_ci(sensitivity_8b, seed + 402, resamples),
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
            "l22_video_minus_text": l22_video,
            "l27_text_minus_video": l27_text,
            "relative_depth_switch": switch,
        },
        "handoff_endpoints": handoff_endpoints,
        "secondary_l25_hybrid": bool(abs(dominance["25"]["mean"]) <= 0.20),
        "coherence": {
            "joint_minus_best_partial": coherence_gain,
            "best_partial_agreement": float(best_partial.mean()) if len(best_partial) else 0.0,
            "joint_agreement": float(j25.mean()) if len(j25) else 0.0,
            "num_incompatible_resolved": len(incompatible_ids),
            "qa_ids": incompatible_ids,
            "dimensions": sorted({str(row["dimension"]) for row in incompatible_rows}),
            "formats": sorted({str(row["question_type"]) for row in incompatible_rows}),
        },
        "coherence_endpoints": coherence_endpoints,
        "cross_model_exploratory": cross_model,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.4 Qwen3-VL-8B Relative-Depth Handoff",
        "",
        "## Execution",
        "",
        f"- Fixed videos: `{result['num_groups']}`; reversal-sensitive: `{sensitive['n']}`.",
        f"- Sensitive breadth: `{len(sensitive['dimensions'])}` dimensions, formats `{sensitive['formats']}`.",
        f"- All execution gates: `{result['execution_gates']['all_execution_gates']}`.",
        f"- Original/reversed accuracy: `{behavior['original_accuracy']:.3f}/{behavior['reversed_accuracy_on_original_label']:.3f}`; instability `{behavior['answer_instability']['mean']:.3f}`.",
        "",
        "## Relative-Depth Handoff",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Joint reachability | {result['handoff_endpoints']['joint_reachability']} | n/a | n/a |",
    ]
    for endpoint, label, key in [
        ("l22_video_dominance", "L22 video dominance", "l22_video_minus_text"),
        ("l27_text_dominance", "L27 text dominance", "l27_text_minus_video"),
        ("relative_depth_switch", "L22-to-L27 switch", "relative_depth_switch"),
    ]:
        item = result["handoff_contrasts"][key]
        lines.append(
            f"| {label} | {result['handoff_endpoints'][endpoint]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| All handoff endpoints | {result['handoff_endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            f"- Secondary L25 hybrid: `{result['secondary_l25_hybrid']}`; dominance `{result['dominance']['25']['mean']:.6f}`.",
            "",
            "## L25 Coherence",
            "",
            f"- Resolved incompatible groups: `{result['coherence']['num_incompatible_resolved']}` across `{len(result['coherence']['dimensions'])}` dimensions and formats `{result['coherence']['formats']}`.",
            f"- Joint-minus-best-partial: `{result['coherence']['joint_minus_best_partial']['mean']:.6f}`, CI `[{result['coherence']['joint_minus_best_partial']['ci_low']:.6f}, {result['coherence']['joint_minus_best_partial']['ci_high']:.6f}]`.",
            f"- Endpoints: `{result['coherence_endpoints']}`.",
            "",
            "## Cross-Model Audit",
            "",
            f"- Sensitive overlap/Jaccard with 32B: `{result['cross_model_exploratory']['shared_sensitive_n']}` / `{result['cross_model_exploratory']['sensitive_jaccard']:.4f}`.",
            f"- Original/reversed answer agreement with 32B: `{result['cross_model_exploratory']['original_answer_agreement']:.3f}/{result['cross_model_exploratory']['reversed_answer_agreement']:.3f}`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--h53-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.input), load_json(args.h53_reference_input), args.seed, args.resamples
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
