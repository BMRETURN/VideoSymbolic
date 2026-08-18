#!/usr/bin/env python3
"""Analyze independent Qwen3-VL-2B handoff and three-scale topology."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_h19_generation_rescue import load_json
from analyze_h56_qwen3_8b_independent_handoff import analyze as analyze_h56
from probe_h56_qwen3_8b_independent_handoff import h51_baseline_lookup
from probe_h58_qwen3_2b_independent_handoff import LAYERS, MECHANISM_LAYERS, N


LAYER_TO_H56 = {3: 3, 9: 13, 12: 16, 15: 19}
H56_TO_LAYER = {value: key for key, value in LAYER_TO_H56.items()}


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _map_condition(name: str, layer_map: dict[int, int]) -> str:
    prefix, region = name.split("_", 1)
    return f"l{layer_map[int(prefix[1:])]}_{region}"


def _as_h56_probe(probe: dict[str, Any]) -> dict[str, Any]:
    return {
        **probe,
        "profile": "h56_qwen3_8b_independent_handoff",
        "model": "qwen3_vl_8b_instruct",
        "layers": [3, 13, 16, 19],
        "mechanism_layers": [13, 16, 19],
        "rows": [
            {
                **row,
                "layer": LAYER_TO_H56[int(row["layer"])],
                "condition": _map_condition(str(row["condition"]), LAYER_TO_H56),
            }
            for row in probe["rows"]
        ],
    }


def analyze(
    probe: dict[str, Any],
    h51_reference: dict[str, Any],
    h56_reference: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if probe.get("profile") != "h58_qwen3_2b_independent_handoff":
        raise ValueError("Unexpected H5.8 probe profile")
    if probe.get("model") != "qwen3_vl_2b_instruct" or probe.get("failures"):
        raise ValueError("Invalid H5.8 model or probe failures")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.8 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N:
        raise ValueError("H5.8 requires 100 unique videos")
    if int(probe.get("num_overlap_with_discovery", -1)) != 0:
        raise ValueError("H5.8 discovery-set independence audit failed")
    if list(probe.get("layers", [])) != LAYERS or list(probe.get("mechanism_layers", [])) != MECHANISM_LAYERS:
        raise ValueError("H5.8 layer grid differs from the frozen protocol")
    if probe.get("surface") != "decoder_layer_input_residual" or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("H5.8 intervention surface or alpha is invalid")

    base = analyze_h56(_as_h56_probe(probe), h51_reference, seed, resamples)
    condition_rates = {
        _map_condition(name, H56_TO_LAYER): value
        for name, value in base["condition_rates"].items()
    }
    dominance = {
        str(H56_TO_LAYER[int(layer)]): value for layer, value in base["dominance"].items()
    }
    contrasts = {
        "l9_video_minus_text": base["handoff_contrasts"]["l13_video_minus_text"],
        "l15_text_minus_video": base["handoff_contrasts"]["l19_text_minus_video"],
        "l9_to_l15_switch": base["handoff_contrasts"]["l13_to_l19_switch"],
    }
    handoff_endpoints = {
        "joint_reachability": base["handoff_endpoints"]["joint_reachability"],
        "l9_video_dominance": base["handoff_endpoints"]["l13_video_dominance"],
        "l15_text_dominance": base["handoff_endpoints"]["l19_text_dominance"],
        "full_sign_switch": base["handoff_endpoints"]["early_depth_switch"],
        "all_confirmatory": base["handoff_endpoints"]["all_confirmatory"],
    }
    coherence_endpoints = {
        "mechanism_activation": base["coherence_endpoints"]["mechanism_activation"],
        "coherence_restoration": base["coherence_endpoints"]["coherence_restoration"],
        "l12_joint_reachability": base["coherence_endpoints"]["l16_joint_reachability"],
        "all_confirmatory": base["coherence_endpoints"]["all_confirmatory"],
    }

    stage_depths = {
        "2b": {"video_dominant": 9 / 28, "coherence": 12 / 28, "text_dominant": 15 / 28},
        "8b": {"video_dominant": 13 / 36, "coherence": 16 / 36, "text_dominant": 19 / 36},
        "32b": {"video_dominant": 40 / 64, "coherence": 44 / 64, "text_dominant": 48 / 64},
    }
    stage_names = ["video_dominant", "coherence", "text_dominant"]
    low_scale_differences = {
        stage: abs(stage_depths["2b"][stage] - stage_depths["8b"][stage])
        for stage in stage_names
    }
    thirty_two_b_deferrals = {
        stage: stage_depths["32b"][stage]
        - max(stage_depths["2b"][stage], stage_depths["8b"][stage])
        for stage in stage_names
    }
    topology_eligible = bool(
        handoff_endpoints["all_confirmatory"] and coherence_endpoints["all_confirmatory"]
    )
    topology_endpoints = {
        "eligible_after_2b_confirmation": topology_eligible,
        "low_scale_plateau": all(value <= 0.05 for value in low_scale_differences.values()),
        "thirty_two_b_deferral": all(
            value >= 0.15 for value in thirty_two_b_deferrals.values()
        ),
    }
    topology_endpoints["all_confirmatory"] = bool(
        topology_eligible
        and topology_endpoints["low_scale_plateau"]
        and topology_endpoints["thirty_two_b_deferral"]
    )

    baseline_2b = {str(row["qa_id"]): row for row in probe["baseline_rows"]}
    baseline_8b = {str(row["qa_id"]): row for row in h56_reference["baseline_rows"]}
    baseline_32b = h51_baseline_lookup(h51_reference)
    if set(baseline_2b) != set(baseline_8b) or set(baseline_2b) != set(baseline_32b):
        raise ValueError("H5.8 three-scale baseline identity mismatch")
    qa_ids = sorted(baseline_2b)
    sensitive_sets = {
        "2b": {q for q in qa_ids if baseline_2b[q]["reversal_sensitive"]},
        "8b": {q for q in qa_ids if baseline_8b[q]["reversal_sensitive"]},
        "32b": {q for q in qa_ids if baseline_32b[q]["reversal_sensitive"]},
    }
    cross_model = {
        "sensitive_n": {key: len(value) for key, value in sensitive_sets.items()},
        "sensitive_jaccard_2b_8b": _jaccard(sensitive_sets["2b"], sensitive_sets["8b"]),
        "sensitive_jaccard_2b_32b": _jaccard(sensitive_sets["2b"], sensitive_sets["32b"]),
        "original_answer_agreement_2b_8b": _rate(
            [baseline_2b[q]["original_parsed"] == baseline_8b[q]["original_parsed"] for q in qa_ids]
        ),
        "original_answer_agreement_2b_32b": _rate(
            [baseline_2b[q]["original_parsed"] == baseline_32b[q]["original_parsed"] for q in qa_ids]
        ),
        "reversed_answer_agreement_2b_8b": _rate(
            [baseline_2b[q]["reversed_parsed"] == baseline_8b[q]["reversed_parsed"] for q in qa_ids]
        ),
        "reversed_answer_agreement_2b_32b": _rate(
            [baseline_2b[q]["reversed_parsed"] == baseline_32b[q]["reversed_parsed"] for q in qa_ids]
        ),
    }
    return {
        "num_groups": N,
        "model": "Qwen3-VL-2B-Instruct",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "execution_gates": base["execution_gates"],
        "behavior": base["behavior"],
        "reversal_sensitive": base["reversal_sensitive"],
        "condition_rates": condition_rates,
        "dominance": dominance,
        "handoff_contrasts": contrasts,
        "handoff_endpoints": handoff_endpoints,
        "secondary_l12_hybrid": bool(abs(dominance["12"]["mean"]) <= 0.20),
        "coherence": base["coherence"],
        "coherence_endpoints": coherence_endpoints,
        "three_scale_topology": {
            "stage_relative_depths": stage_depths,
            "low_scale_absolute_differences": low_scale_differences,
            "thirty_two_b_deferrals": thirty_two_b_deferrals,
            "endpoints": topology_endpoints,
            "interpretation": "nonlinear three-scale topology, not a universal scaling law",
        },
        "cross_model_exploratory": cross_model,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.8 Independent Qwen3-VL-2B Handoff Confirmation",
        "",
        "## Execution",
        "",
        f"- Fixed independent videos: `{result['num_groups']}`; reversal-sensitive: `{sensitive['n']}`.",
        f"- Sensitive breadth: `{len(sensitive['dimensions'])}` dimensions, formats `{sensitive['formats']}`.",
        f"- All execution gates: `{result['execution_gates']['all_execution_gates']}`.",
        f"- Original/reversed accuracy: `{behavior['original_accuracy']:.3f}/{behavior['reversed_accuracy_on_original_label']:.3f}`; instability `{behavior['answer_instability']['mean']:.3f}`.",
        "",
        "## Handoff",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Joint reachability | {result['handoff_endpoints']['joint_reachability']} | n/a | n/a |",
    ]
    for endpoint, label, key in [
        ("l9_video_dominance", "L9 video dominance", "l9_video_minus_text"),
        ("l15_text_dominance", "L15 text dominance", "l15_text_minus_video"),
        ("full_sign_switch", "L9-to-L15 switch", "l9_to_l15_switch"),
    ]:
        item = result["handoff_contrasts"][key]
        lines.append(
            f"| {label} | {result['handoff_endpoints'][endpoint]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| All handoff endpoints | {result['handoff_endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            f"- Secondary L12 hybrid: `{result['secondary_l12_hybrid']}`; dominance `{result['dominance']['12']['mean']:.6f}`.",
            "",
            "## L12 Coherence",
            "",
            f"- Resolved incompatible groups: `{result['coherence']['num_incompatible_resolved']}` across `{len(result['coherence']['dimensions'])}` dimensions and formats `{result['coherence']['formats']}`.",
            f"- Joint-minus-best-partial: `{result['coherence']['joint_minus_best_partial']['mean']:.6f}`, CI `[{result['coherence']['joint_minus_best_partial']['ci_low']:.6f}, {result['coherence']['joint_minus_best_partial']['ci_high']:.6f}]`.",
            f"- All coherence endpoints: `{result['coherence_endpoints']['all_confirmatory']}`.",
            "",
            "## Three-Scale Topology",
            "",
            f"- Endpoints: `{result['three_scale_topology']['endpoints']}`.",
            f"- Low-scale absolute relative-depth differences: `{result['three_scale_topology']['low_scale_absolute_differences']}`.",
            f"- 32B relative-depth deferrals: `{result['three_scale_topology']['thirty_two_b_deferrals']}`.",
            "- Interpretation is limited to a nonlinear three-scale topology in this family and task, not a universal scaling law.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--h51-reference-input", type=Path, required=True)
    parser.add_argument("--h56-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.input),
        load_json(args.h51_reference_input),
        load_json(args.h56_reference_input),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
