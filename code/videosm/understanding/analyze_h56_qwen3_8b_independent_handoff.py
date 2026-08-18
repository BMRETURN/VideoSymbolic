#!/usr/bin/env python3
"""Analyze the independent Qwen3-VL-8B early-handoff confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_h19_generation_rescue import load_json
from analyze_h54_qwen3_8b_relative_handoff import analyze as analyze_h54
from probe_h56_qwen3_8b_independent_handoff import (
    LAYERS,
    MECHANISM_LAYERS,
    N,
    h51_baseline_lookup,
)


LAYER_TO_H54 = {3: 3, 13: 22, 16: 25, 19: 27}
H54_TO_LAYER = {value: key for key, value in LAYER_TO_H54.items()}


def _map_condition(name: str, layer_map: dict[int, int]) -> str:
    prefix, region = name.split("_", 1)
    layer = int(prefix[1:])
    return f"l{layer_map[layer]}_{region}"


def _as_h54_probe(probe: dict[str, Any]) -> dict[str, Any]:
    mapped_rows = []
    for row in probe["rows"]:
        mapped_layer = LAYER_TO_H54[int(row["layer"])]
        mapped_rows.append(
            {
                **row,
                "layer": mapped_layer,
                "condition": _map_condition(str(row["condition"]), LAYER_TO_H54),
            }
        )
    return {
        **probe,
        "profile": "h54_qwen3_8b_relative_handoff",
        "layers": [3, 22, 25, 27],
        "mechanism_layers": [22, 25, 27],
        "relative_depth_mapping": {"22": 40, "25": 44, "27": 48},
        "rows": mapped_rows,
    }


def analyze(
    probe: dict[str, Any], h51_reference: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if probe.get("profile") != "h56_qwen3_8b_independent_handoff":
        raise ValueError("Unexpected H5.6 probe profile")
    if probe.get("model") != "qwen3_vl_8b_instruct" or probe.get("failures"):
        raise ValueError("Invalid H5.6 model or probe failures")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.6 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N:
        raise ValueError("H5.6 requires 100 unique videos")
    if int(probe.get("num_overlap_with_discovery", -1)) != 0:
        raise ValueError("H5.6 discovery-set independence audit failed")
    if list(probe.get("layers", [])) != LAYERS or list(probe.get("mechanism_layers", [])) != MECHANISM_LAYERS:
        raise ValueError("H5.6 layer grid differs from the frozen protocol")
    if probe.get("surface") != "decoder_layer_input_residual" or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("H5.6 intervention surface or alpha is invalid")

    reference_rows = list(h51_baseline_lookup(h51_reference).values())
    base = analyze_h54(
        _as_h54_probe(probe), {"baseline_rows": reference_rows}, seed, resamples
    )
    condition_rates = {
        _map_condition(name, H54_TO_LAYER): value
        for name, value in base["condition_rates"].items()
    }
    dominance = {
        str(H54_TO_LAYER[int(layer)]): value for layer, value in base["dominance"].items()
    }
    contrasts = {
        "l13_video_minus_text": base["handoff_contrasts"]["l22_video_minus_text"],
        "l19_text_minus_video": base["handoff_contrasts"]["l27_text_minus_video"],
        "l13_to_l19_switch": base["handoff_contrasts"]["relative_depth_switch"],
    }
    handoff_endpoints = {
        "joint_reachability": base["handoff_endpoints"]["joint_reachability"],
        "l13_video_dominance": base["handoff_endpoints"]["l22_video_dominance"],
        "l19_text_dominance": base["handoff_endpoints"]["l27_text_dominance"],
        "early_depth_switch": base["handoff_endpoints"]["relative_depth_switch"],
        "all_confirmatory": base["handoff_endpoints"]["all_confirmatory"],
    }
    coherence_endpoints = {
        "mechanism_activation": base["coherence_endpoints"]["mechanism_activation"],
        "coherence_restoration": base["coherence_endpoints"]["coherence_restoration"],
        "l16_joint_reachability": base["coherence_endpoints"]["l25_joint_reachability"],
        "all_confirmatory": base["coherence_endpoints"]["all_confirmatory"],
    }
    scale_topology = {
        "eligible": bool(
            handoff_endpoints["all_confirmatory"] and coherence_endpoints["all_confirmatory"]
        ),
        "qwen3_vl_8b": {
            "layers": {"video_dominant": 13, "coherence": 16, "text_dominant": 19},
            "relative_depths": {"video_dominant": 13 / 36, "coherence": 16 / 36, "text_dominant": 19 / 36},
        },
        "qwen3_vl_32b": {
            "layers": {"video_dominant": 40, "coherence": 44, "text_dominant": 48},
            "relative_depths": {"video_dominant": 40 / 64, "coherence": 44 / 64, "text_dominant": 48 / 64},
        },
        "interpretation": "two-scale association, not a universal scaling law",
    }
    execution_gates = {
        **base["execution_gates"],
        "independent_from_discovery_videos": True,
    }
    execution_gates["all_execution_gates"] = all(
        value for key, value in execution_gates.items() if key != "all_execution_gates"
    )
    return {
        "num_groups": N,
        "model": "Qwen3-VL-8B-Instruct",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "execution_gates": execution_gates,
        "behavior": base["behavior"],
        "reversal_sensitive": base["reversal_sensitive"],
        "condition_rates": condition_rates,
        "dominance": dominance,
        "handoff_contrasts": contrasts,
        "handoff_endpoints": handoff_endpoints,
        "secondary_l16_hybrid": bool(abs(dominance["16"]["mean"]) <= 0.20),
        "coherence": base["coherence"],
        "coherence_endpoints": coherence_endpoints,
        "cross_model_exploratory": base["cross_model_exploratory"],
        "scale_topology_synthesis": scale_topology,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.6 Independent Qwen3-VL-8B Early Handoff Confirmation",
        "",
        "## Execution",
        "",
        f"- Fixed independent videos: `{result['num_groups']}`; reversal-sensitive: `{sensitive['n']}`.",
        f"- Sensitive breadth: `{len(sensitive['dimensions'])}` dimensions, formats `{sensitive['formats']}`.",
        f"- All execution gates: `{result['execution_gates']['all_execution_gates']}`.",
        f"- Original/reversed accuracy: `{behavior['original_accuracy']:.3f}/{behavior['reversed_accuracy_on_original_label']:.3f}`; instability `{behavior['answer_instability']['mean']:.3f}`.",
        "",
        "## Early Handoff",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Joint reachability | {result['handoff_endpoints']['joint_reachability']} | n/a | n/a |",
    ]
    for endpoint, label, key in [
        ("l13_video_dominance", "L13 video dominance", "l13_video_minus_text"),
        ("l19_text_dominance", "L19 text dominance", "l19_text_minus_video"),
        ("early_depth_switch", "L13-to-L19 switch", "l13_to_l19_switch"),
    ]:
        item = result["handoff_contrasts"][key]
        lines.append(
            f"| {label} | {result['handoff_endpoints'][endpoint]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| All handoff endpoints | {result['handoff_endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            f"- Secondary L16 hybrid: `{result['secondary_l16_hybrid']}`; dominance `{result['dominance']['16']['mean']:.6f}`.",
            "",
            "## L16 Coherence",
            "",
            f"- Resolved incompatible groups: `{result['coherence']['num_incompatible_resolved']}` across `{len(result['coherence']['dimensions'])}` dimensions and formats `{result['coherence']['formats']}`.",
            f"- Joint-minus-best-partial: `{result['coherence']['joint_minus_best_partial']['mean']:.6f}`, CI `[{result['coherence']['joint_minus_best_partial']['ci_low']:.6f}, {result['coherence']['joint_minus_best_partial']['ci_high']:.6f}]`.",
            f"- All coherence endpoints: `{result['coherence_endpoints']['all_confirmatory']}`.",
            "",
            "## Scale Topology",
            "",
            f"- Synthesis eligible: `{result['scale_topology_synthesis']['eligible']}`.",
            "- Frozen chains: 8B `L13/L16/L19` (36%/44%/53%) versus 32B `L40/L44/L48` (63%/69%/75%).",
            "- Interpretation is limited to a two-scale topology association, not a universal scaling law.",
            "",
            "## Cross-Model Audit",
            "",
            f"- Sensitive overlap/Jaccard with 32B on H5.1: `{result['cross_model_exploratory']['shared_sensitive_n']}` / `{result['cross_model_exploratory']['sensitive_jaccard']:.4f}`.",
            f"- Original/reversed answer agreement with 32B: `{result['cross_model_exploratory']['original_answer_agreement']:.3f}/{result['cross_model_exploratory']['reversed_answer_agreement']:.3f}`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--h51-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.input), load_json(args.h51_reference_input), args.seed, args.resamples
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
