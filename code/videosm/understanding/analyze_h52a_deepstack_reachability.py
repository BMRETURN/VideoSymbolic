#!/usr/bin/env python3
"""Analyze whether Qwen3-VL deepstack reinjection explains H5.2 L0 failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_h52_narrativetrack_boundary_scan import N
from probe_h52a_deepstack_reachability import LAYERS


ALL_LAYERS = [0, *LAYERS]


def condition(layer: int) -> str:
    return f"l{layer}_video_and_downstream"


def analyze(
    audit: dict[str, Any], h52_scan: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if audit.get("profile") != "h52a_deepstack_reachability" or audit.get("failures"):
        raise ValueError("Invalid H5.2a probe")
    if int(audit.get("num_groups", 0)) != N or int(audit.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.2a requires 27 complete groups")
    if list(audit.get("layers", [])) != LAYERS or int(audit.get("reused_layer", -1)) != 0:
        raise ValueError("H5.2a layer grid differs from the frozen protocol")
    qa_ids = [str(value) for value in audit["qa_ids"]]
    expected = {(qa_id, condition(layer)) for qa_id in qa_ids for layer in LAYERS}
    lookup = {(str(row["qa_id"]), str(row["condition"])): row for row in audit["rows"]}
    if len(qa_ids) != N or set(lookup) != expected:
        raise ValueError("H5.2a condition grid is incomplete")
    if any(int(row["hook_patches"]) != 1 for row in audit["rows"]):
        raise ValueError("A H5.2a hook did not patch exactly once")
    h52_l0 = {
        str(row["qa_id"]): row
        for row in h52_scan["rows"]
        if row["condition"] == condition(0) and str(row["qa_id"]) in qa_ids
    }
    if set(h52_l0) != set(qa_ids):
        raise ValueError("H5.2 L0 joint anchor is incomplete")

    identity_keys = ["relative_video_path", "sampled_frame_hash", "original_parsed", "reversed_parsed"]
    identity_valid = all(
        lookup[(qa_id, condition(1))][key] == h52_l0[qa_id][key]
        for qa_id in qa_ids
        for key in identity_keys
    )
    layout_valid = all(
        bool(row["layout_equal"]) and bool(row["shape_equal"]) for row in audit["rows"]
    )
    parse_valid = all(bool(row["patched_parsed"]) for row in audit["rows"])
    vectors: dict[int, np.ndarray] = {
        0: np.array(
            [int(h52_l0[qa_id]["matches_original_reference"]) for qa_id in qa_ids],
            dtype=np.float64,
        )
    }
    for layer in LAYERS:
        vectors[layer] = np.array(
            [
                int(lookup[(qa_id, condition(layer))]["matches_original_reference"])
                for qa_id in qa_ids
            ],
            dtype=np.float64,
        )
    profiles = {
        str(layer): {
            "original_reference_agreement": float(vectors[layer].mean()),
            "agreement_ci": bootstrap_mean_ci(vectors[layer], seed + layer, resamples),
        }
        for layer in ALL_LAYERS
    }
    rates = [float(vectors[layer].mean()) for layer in ALL_LAYERS]
    recovery_gain = bootstrap_mean_ci(vectors[3] - vectors[0], seed + 20, resamples)
    integrity = {
        "complete_zero_failure_single_hook": True,
        "identity_preserved": identity_valid,
        "layout_preserved": layout_valid,
        "all_outputs_parse": parse_valid,
    }
    integrity["all_gates"] = all(integrity.values())
    endpoints = {
        "injection_exit_reachability": bool(rates[-1] >= 0.95),
        "ordered_recovery": all(left <= right for left, right in zip(rates, rates[1:])),
        "recovery_gain": bool(recovery_gain["mean"] >= 0.20 and recovery_gain["ci_low"] > 0),
    }
    endpoints["all_confirmatory"] = bool(integrity["all_gates"] and all(endpoints.values()))
    return {
        "num_groups": N,
        "layers": ALL_LAYERS,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "integrity_gates": integrity,
        "layer_profiles": profiles,
        "recovery_gain_l3_minus_l0": recovery_gain,
        "endpoints": endpoints,
        "interpretation": (
            "post_layer_deepstack_reinjection_explains_l0_failure"
            if endpoints["all_confirmatory"]
            else "deepstack_reinjection_explanation_not_confirmed"
        ),
        "h52_boundary_status_unchanged": "technical_gate_failed_boundary_selection_not_actionable",
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# H5.2a DeepStack Reachability Audit",
        "",
        "## Integrity",
        "",
        f"- Groups: `{result['num_groups']}`; all integrity gates: `{result['integrity_gates']['all_gates']}`.",
        "",
        "## Architecture Evidence",
        "",
        "- The checkpoint vision config exposes three deepstack features selected at vision depths `[8, 16, 24]`.",
        "- The Qwen3-VL language forward loop adds those three tensors after language decoder layers 0, 1, and 2, respectively.",
        "- Therefore an input-residual patch at L0, L1, or L2 is followed by three, two, or one recipient-derived visual additions; L3 is the first input surface after all additions.",
        "",
        "## Ordered Recovery",
        "",
        "| Joint patch layer | Original-answer agreement | 95% paired-bootstrap CI |",
        "|---:|---:|---:|",
    ]
    for layer in result["layers"]:
        item = result["layer_profiles"][str(layer)]
        ci = item["agreement_ci"]
        lines.append(
            f"| {layer} | {item['original_reference_agreement']:.6f} | [{ci['ci_low']:.6f}, {ci['ci_high']:.6f}] |"
        )
    gain = result["recovery_gain_l3_minus_l0"]
    lines.extend(
        [
            "",
            "## Confirmatory Endpoints",
            "",
            f"- Injection-exit reachability: `{result['endpoints']['injection_exit_reachability']}`.",
            f"- Ordered recovery: `{result['endpoints']['ordered_recovery']}`.",
            f"- L3-minus-L0 gain: `{gain['mean']:.6f}`, CI `[{gain['ci_low']:.6f}, {gain['ci_high']:.6f}]`; passed `{result['endpoints']['recovery_gain']}`.",
            f"- All confirmatory: `{result['endpoints']['all_confirmatory']}`.",
            "",
            "## Interpretation",
            "",
            f"`{result['interpretation']}`.",
            "H5.2 remains technically inconclusive under its frozen protocol; this post-hoc audit does not retroactively change its boundary status.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-input", type=Path, required=True)
    parser.add_argument("--h52-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.audit_input), load_json(args.h52_input), args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
