#!/usr/bin/env python3
"""Analyze H5.5 early Qwen3-VL-8B handoff and coherence discovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_h55_qwen3_8b_early_boundary_scan import ANCHOR_LAYER, LAYERS, N


ALL_LAYERS = [*LAYERS, ANCHOR_LAYER]
REGIONS = ["video_all", "post_video_text", "video_and_downstream"]


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze(
    scan: dict[str, Any], h54_reference: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if scan.get("profile") != "h55_qwen3_8b_early_boundary_scan" or scan.get("failures"):
        raise ValueError("Invalid H5.5 probe")
    if int(scan.get("num_groups", 0)) != N or int(scan.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.5 requires all 23 groups")
    if list(scan.get("layers", [])) != LAYERS or int(scan.get("anchor_layer", -1)) != ANCHOR_LAYER:
        raise ValueError("H5.5 layer grid differs from the frozen protocol")
    qa_ids = [str(value) for value in scan["qa_ids"]]
    expected_scan = {
        (qa_id, condition(layer, region))
        for qa_id in qa_ids
        for layer in LAYERS
        for region in REGIONS
    }
    scan_lookup = {(str(row["qa_id"]), str(row["condition"])): row for row in scan["rows"]}
    if len(qa_ids) != N or set(scan_lookup) != expected_scan:
        raise ValueError("H5.5 condition grid is incomplete")
    anchor_names = {condition(ANCHOR_LAYER, region) for region in REGIONS}
    anchor_lookup = {
        (str(row["qa_id"]), str(row["condition"])): row
        for row in h54_reference["rows"]
        if str(row["qa_id"]) in qa_ids and str(row["condition"]) in anchor_names
    }
    if set(anchor_lookup) != {
        (qa_id, name) for qa_id in qa_ids for name in anchor_names
    }:
        raise ValueError("H5.4 L22 anchor is incomplete")
    baseline_by_id = {str(row["qa_id"]): row for row in h54_reference["baseline_rows"]}
    identity_keys = [
        "relative_video_path",
        "question_type",
        "dimension",
        "expected_answer",
        "answer_space",
        "prompt",
        "sampled_frame_hash",
        "original_parsed",
        "reversed_parsed",
    ]
    identity_valid = all(
        scan_lookup[(qa_id, condition(4, "video_all"))][key] == baseline_by_id[qa_id][key]
        for qa_id in qa_ids
        for key in identity_keys
    )
    hook_valid = all(int(row["hook_patches"]) == 1 for row in scan["rows"])
    layout_valid = all(
        bool(row["layout_equal"]) and bool(row["shape_equal"]) for row in scan["rows"]
    )
    parse_valid = all(bool(row["patched_parsed"]) for row in scan["rows"])

    vectors: dict[int, dict[str, np.ndarray]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for offset, layer in enumerate(ALL_LAYERS):
        lookup = anchor_lookup if layer == ANCHOR_LAYER else scan_lookup
        layer_vectors = {}
        profile = {}
        for region_index, region in enumerate(REGIONS):
            rows = [lookup[(qa_id, condition(layer, region))] for qa_id in qa_ids]
            vector = np.array(
                [int(row["matches_original_reference"]) for row in rows], dtype=np.float64
            )
            layer_vectors[region] = vector
            profile[region] = {
                "original_reference_agreement": float(vector.mean()),
                "agreement_ci": bootstrap_mean_ci(
                    vector, seed + offset * 20 + region_index, resamples
                ),
                "parse_rate": _rate([bool(row["patched_parsed"]) for row in rows]),
            }
        dominance = layer_vectors["video_all"] - layer_vectors["post_video_text"]
        best_partial = np.maximum(
            layer_vectors["video_all"], layer_vectors["post_video_text"]
        )
        coherence = layer_vectors["video_and_downstream"] - best_partial
        layer_vectors["dominance"] = dominance
        layer_vectors["coherence"] = coherence
        profile["video_minus_text"] = bootstrap_mean_ci(
            dominance, seed + offset * 20 + 3, resamples
        )
        profile["joint_minus_best_partial"] = bootstrap_mean_ci(
            coherence, seed + offset * 20 + 4, resamples
        )
        incompatible_indices = np.flatnonzero(
            (best_partial == 0) & (layer_vectors["video_and_downstream"] == 1)
        )
        incompatible_ids = [qa_ids[index] for index in incompatible_indices]
        incompatible_rows = [baseline_by_id[qa_id] for qa_id in incompatible_ids]
        profile["incompatible"] = {
            "n": len(incompatible_ids),
            "qa_ids": incompatible_ids,
            "dimensions": sorted({str(row["dimension"]) for row in incompatible_rows}),
            "formats": sorted({str(row["question_type"]) for row in incompatible_rows}),
        }
        vectors[layer] = layer_vectors
        profiles[str(layer)] = profile

    joint_reachability = all(
        profiles[str(layer)]["video_and_downstream"]["original_reference_agreement"] >= 0.95
        and profiles[str(layer)]["video_and_downstream"]["parse_rate"] >= 0.95
        for layer in ALL_LAYERS
    )
    integrity = {
        "complete_zero_failure_single_hook": hook_valid,
        "identity_preserved": identity_valid,
        "layout_preserved": layout_valid,
        "all_outputs_parse": parse_valid,
        "joint_reachability": joint_reachability,
    }
    integrity["all_gates"] = all(integrity.values())

    adjacent = []
    for offset, (left, right) in enumerate(zip(ALL_LAYERS, ALL_LAYERS[1:])):
        decline = bootstrap_mean_ci(
            vectors[left]["dominance"] - vectors[right]["dominance"],
            seed + 300 + offset,
            resamples,
        )
        strong = bool(
            profiles[str(left)]["video_minus_text"]["mean"] >= 0.20
            and profiles[str(right)]["video_minus_text"]["mean"] <= -0.20
        )
        adjacent.append(
            {
                "left": left,
                "right": right,
                "interval": f"(L{left}, L{right}]",
                "strong": strong,
                "dominance_decline": decline,
            }
        )
    strong_candidates = [item for item in adjacent if item["strong"]]
    boundary_pool = strong_candidates or adjacent
    selected_boundary = max(
        boundary_pool,
        key=lambda item: (item["dominance_decline"]["mean"], -item["left"]),
    )
    selected_boundary = {
        **selected_boundary,
        "strength": "strong" if strong_candidates else "weak",
    }

    eligible_coherence = []
    for layer in ALL_LAYERS:
        incompatible = profiles[str(layer)]["incompatible"]
        if (
            incompatible["n"] >= 4
            and len(incompatible["dimensions"]) >= 3
            and set(incompatible["formats"]) == {"binary", "mc"}
        ):
            eligible_coherence.append(layer)
    selected_coherence = None
    if eligible_coherence:
        selected_layer = max(
            eligible_coherence,
            key=lambda layer: (
                profiles[str(layer)]["joint_minus_best_partial"]["mean"],
                -layer,
            ),
        )
        selected_coherence = {
            "layer": selected_layer,
            "gain": profiles[str(selected_layer)]["joint_minus_best_partial"],
            "incompatible": profiles[str(selected_layer)]["incompatible"],
        }
    dominance_rates = [profiles[str(layer)]["video_minus_text"]["mean"] for layer in ALL_LAYERS]
    return {
        "num_groups": N,
        "layers": ALL_LAYERS,
        "scanned_layers": LAYERS,
        "reused_anchor_layer": ANCHOR_LAYER,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "integrity_gates": integrity,
        "layer_profiles": profiles,
        "adjacent_declines": adjacent,
        "selected_boundary": selected_boundary,
        "selected_coherence_zone": selected_coherence,
        "dominance_nonincreasing": all(
            left >= right for left, right in zip(dominance_rates, dominance_rates[1:])
        ),
        "claim_status": "discovery_only_requires_independent_confirmation",
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# H5.5 Qwen3-VL-8B Early Boundary Scan",
        "",
        "## Integrity",
        "",
        f"- Frozen 8B-sensitive groups: `{result['num_groups']}`; all gates: `{result['integrity_gates']['all_gates']}`.",
        "",
        "## Layer Profile",
        "",
        "| Layer | Video agreement | Text agreement | Joint agreement | Video-text dominance (95% CI) | Joint-best-partial (95% CI) | Incompatible |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for layer in result["layers"]:
        profile = result["layer_profiles"][str(layer)]
        dominance = profile["video_minus_text"]
        coherence = profile["joint_minus_best_partial"]
        lines.append(
            f"| {layer} | {profile['video_all']['original_reference_agreement']:.4f} | {profile['post_video_text']['original_reference_agreement']:.4f} | {profile['video_and_downstream']['original_reference_agreement']:.4f} | "
            f"{dominance['mean']:.4f} [{dominance['ci_low']:.4f}, {dominance['ci_high']:.4f}] | "
            f"{coherence['mean']:.4f} [{coherence['ci_low']:.4f}, {coherence['ci_high']:.4f}] | {profile['incompatible']['n']} |"
        )
    boundary = result["selected_boundary"]
    decline = boundary["dominance_decline"]
    lines.extend(
        [
            "",
            "## Discovery Selection",
            "",
            f"- Boundary: `{boundary['interval']}` (`{boundary['strength']}`), decline `{decline['mean']:.6f}`, CI `[{decline['ci_low']:.6f}, {decline['ci_high']:.6f}]`.",
            f"- Dominance nonincreasing: `{result['dominance_nonincreasing']}`.",
        ]
    )
    coherence = result["selected_coherence_zone"]
    if coherence is None:
        lines.append("- Coherence zone: `unresolved`; no layer passed the frozen activation gate.")
    else:
        lines.append(
            f"- Coherence zone: `L{coherence['layer']}`; gain `{coherence['gain']['mean']:.6f}`, CI `[{coherence['gain']['ci_low']:.6f}, {coherence['gain']['ci_high']:.6f}]`; incompatible `{coherence['incompatible']['n']}`."
        )
    lines.extend(
        [
            "- Discovery-only: the selected layer(s) require confirmation on the independent H5.1 video set.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-input", type=Path, required=True)
    parser.add_argument("--h54-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.scan_input), load_json(args.h54_reference_input), args.seed, args.resamples
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
