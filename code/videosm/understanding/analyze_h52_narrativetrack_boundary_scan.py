#!/usr/bin/env python3
"""Analyze the H5.2 discovery scan and select a frozen H5.3 boundary."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci
from probe_h52_narrativetrack_boundary_scan import JOINT_LAYERS, LAYERS, N


ANCHOR_LAYER = 48
ALL_LAYERS = [*LAYERS, ANCHOR_LAYER]


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def _validate_scan(scan: dict[str, Any]) -> list[str]:
    if scan.get("profile") != "h52_narrativetrack_boundary_scan":
        raise ValueError("Unexpected H5.2 probe profile")
    if scan.get("failures"):
        raise ValueError(f"H5.2 probe failures are present: {scan['failures']}")
    if int(scan.get("num_groups", 0)) != N or int(scan.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.2 requires all 27 groups")
    if list(scan.get("layers", [])) != LAYERS or list(
        scan.get("joint_layers", [])
    ) != JOINT_LAYERS:
        raise ValueError("H5.2 layer grid differs from the frozen protocol")
    if scan.get("surface") != "decoder_layer_input_residual" or float(scan.get("alpha", -1)) != 1.0:
        raise ValueError("H5.2 intervention surface or alpha is invalid")
    if any(int(row.get("hook_patches", 0)) != 1 for row in scan["rows"]):
        raise ValueError("A residual hook did not patch exactly once")
    qa_ids = [str(value) for value in scan.get("qa_ids", [])]
    if len(qa_ids) != N or len(set(qa_ids)) != N:
        raise ValueError("H5.2 QA IDs are incomplete or duplicated")
    expected = {
        condition(layer, region)
        for layer in LAYERS
        for region in ("video_all", "post_video_text")
    }
    expected |= {condition(layer, "video_and_downstream") for layer in JOINT_LAYERS}
    keys = [(str(row["qa_id"]), str(row["condition"])) for row in scan["rows"]]
    if len(keys) != len(set(keys)) or set(keys) != {
        (qa_id, name) for qa_id in qa_ids for name in expected
    }:
        raise ValueError("H5.2 condition grid is incomplete or duplicated")
    return qa_ids


def _h51_anchor(reference: dict[str, Any], qa_ids: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    if reference.get("profile") != "h51_narrativetrack_real_handoff" or reference.get("failures"):
        raise ValueError("Invalid H5.1 anchor run")
    names = {condition(ANCHOR_LAYER, "video_all"), condition(ANCHOR_LAYER, "post_video_text")}
    lookup = {
        (str(row["qa_id"]), str(row["condition"])): row
        for row in reference["rows"]
        if str(row["qa_id"]) in qa_ids and str(row["condition"]) in names
    }
    if set(lookup) != {(qa_id, name) for qa_id in qa_ids for name in names}:
        raise ValueError("H5.1 L48 anchor is incomplete")
    if any(
        not bool(lookup[(qa_id, condition(48, "video_all"))]["reversal_sensitive"])
        for qa_id in qa_ids
    ):
        raise ValueError("H5.2 population contains a non-sensitive H5.1 group")
    return lookup


def analyze(
    scan: dict[str, Any], reference: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    qa_ids = _validate_scan(scan)
    scan_lookup = {
        (str(row["qa_id"]), str(row["condition"])): row for row in scan["rows"]
    }
    anchor_lookup = _h51_anchor(reference, qa_ids)
    reference_base = {
        qa_id: anchor_lookup[(qa_id, condition(48, "video_all"))] for qa_id in qa_ids
    }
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
        scan_lookup[(qa_id, condition(0, "video_all"))][key] == reference_base[qa_id][key]
        for qa_id in qa_ids
        for key in identity_keys
    )
    layout_valid = all(
        bool(row["layout_equal"]) and bool(row["shape_equal"]) for row in scan["rows"]
    )

    vectors: dict[int, dict[str, np.ndarray]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for offset, layer in enumerate(ALL_LAYERS):
        lookup = anchor_lookup if layer == ANCHOR_LAYER else scan_lookup
        layer_vectors: dict[str, np.ndarray] = {}
        profile: dict[str, Any] = {}
        for region_index, region in enumerate(("video_all", "post_video_text")):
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
                "invalid_count": sum(not bool(row["patched_parsed"]) for row in rows),
            }
        dominance = layer_vectors["video_all"] - layer_vectors["post_video_text"]
        layer_vectors["dominance"] = dominance
        profile["video_minus_text"] = bootstrap_mean_ci(
            dominance, seed + offset * 20 + 2, resamples
        )
        vectors[layer] = layer_vectors
        profiles[str(layer)] = profile

    adjacent = []
    for offset, (left, right) in enumerate(zip(ALL_LAYERS, ALL_LAYERS[1:])):
        decline = bootstrap_mean_ci(
            vectors[left]["dominance"] - vectors[right]["dominance"],
            seed + 500 + offset,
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
    pool = strong_candidates or adjacent
    selected = max(pool, key=lambda item: (item["dominance_decline"]["mean"], -item["left"]))
    selected = {**selected, "strength": "strong" if strong_candidates else "weak"}

    joint_controls: dict[str, dict[str, Any]] = {}
    for layer in JOINT_LAYERS:
        rows = [
            scan_lookup[(qa_id, condition(layer, "video_and_downstream"))]
            for qa_id in qa_ids
        ]
        joint_controls[str(layer)] = {
            "original_reference_agreement": _rate(
                [bool(row["matches_original_reference"]) for row in rows]
            ),
            "parse_rate": _rate([bool(row["patched_parsed"]) for row in rows]),
            "invalid_count": sum(not bool(row["patched_parsed"]) for row in rows),
        }
    joint_reachability = all(
        item["original_reference_agreement"] >= 0.95 and item["parse_rate"] >= 0.95
        for item in joint_controls.values()
    )
    integrity = {
        "complete_zero_failure_single_hook": True,
        "h51_identity_preserved": identity_valid,
        "layout_preserved": layout_valid,
        "joint_endpoint_reachability": joint_reachability,
    }
    integrity["all_gates"] = all(integrity.values())

    video_rates = [
        profiles[str(layer)]["video_all"]["original_reference_agreement"]
        for layer in ALL_LAYERS
    ]
    text_rates = [
        profiles[str(layer)]["post_video_text"]["original_reference_agreement"]
        for layer in ALL_LAYERS
    ]
    dominance_rates = [profiles[str(layer)]["video_minus_text"]["mean"] for layer in ALL_LAYERS]
    monotonicity = {
        "video_nonincreasing": all(left >= right for left, right in zip(video_rates, video_rates[1:])),
        "text_nondecreasing": all(left <= right for left, right in zip(text_rates, text_rates[1:])),
        "dominance_nonincreasing": all(
            left >= right for left, right in zip(dominance_rates, dominance_rates[1:])
        ),
    }

    slice_groups: dict[str, list[str]] = defaultdict(list)
    for qa_id in qa_ids:
        row = reference_base[qa_id]
        slice_groups[f"format:{row['question_type']}"].append(qa_id)
        slice_groups[f"dimension:{row['dimension']}"].append(qa_id)
        slice_groups[f"original_correct:{bool(row['original_correct'])}"].append(qa_id)
    slice_selected_contrasts = {}
    left, right = int(selected["left"]), int(selected["right"])
    for name, ids in sorted(slice_groups.items()):
        indices = [qa_ids.index(qa_id) for qa_id in ids]
        values = vectors[left]["dominance"][indices] - vectors[right]["dominance"][indices]
        slice_selected_contrasts[name] = {"n": len(ids), "mean_decline": float(values.mean())}

    coherence = {}
    for layer in JOINT_LAYERS:
        joint = np.array(
            [
                int(
                    scan_lookup[(qa_id, condition(layer, "video_and_downstream"))][
                        "matches_original_reference"
                    ]
                )
                for qa_id in qa_ids
            ],
            dtype=np.float64,
        )
        best_partial = np.maximum(vectors[layer]["video_all"], vectors[layer]["post_video_text"])
        coherence[str(layer)] = {
            "joint_minus_best_partial": bootstrap_mean_ci(
                joint - best_partial, seed + 700 + layer, resamples
            ),
            "neither_partial_but_joint_count": int(np.sum((best_partial == 0) & (joint == 1))),
        }

    claim_status = (
        "discovery_only_requires_new_video_confirmation"
        if integrity["all_gates"]
        else "technical_gate_failed_boundary_selection_not_actionable"
    )
    return {
        "num_groups": N,
        "layers": ALL_LAYERS,
        "scanned_layers": LAYERS,
        "reused_anchor_layer": ANCHOR_LAYER,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "integrity_gates": integrity,
        "joint_controls": joint_controls,
        "layer_profiles": profiles,
        "adjacent_declines": adjacent,
        "selected_boundary": selected,
        "selection_actionable_for_confirmation": bool(integrity["all_gates"]),
        "monotonicity": monotonicity,
        "exploratory_selected_decline_by_slice": slice_selected_contrasts,
        "exploratory_coherence": coherence,
        "claim_status": claim_status,
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# H5.2 NarrativeTrack Natural-Video Handoff Boundary Scan",
        "",
        "## Integrity",
        "",
        f"- Frozen H5.1-sensitive groups: `{result['num_groups']}`.",
        f"- All integrity and endpoint-reachability gates: `{result['integrity_gates']['all_gates']}`.",
        f"- H5.1 L48 reused as an existing anchor: `{result['reused_anchor_layer']}`.",
        "",
        "## Layer Profile",
        "",
        "| Layer | Video agreement (95% CI) | Text agreement (95% CI) | Dominance video-text (95% CI) |",
        "|---:|---:|---:|---:|",
    ]
    for layer in result["layers"]:
        profile = result["layer_profiles"][str(layer)]
        video = profile["video_all"]
        text = profile["post_video_text"]
        dominance = profile["video_minus_text"]
        lines.append(
            f"| {layer} | {video['original_reference_agreement']:.4f} [{video['agreement_ci']['ci_low']:.4f}, {video['agreement_ci']['ci_high']:.4f}] | "
            f"{text['original_reference_agreement']:.4f} [{text['agreement_ci']['ci_low']:.4f}, {text['agreement_ci']['ci_high']:.4f}] | "
            f"{dominance['mean']:.4f} [{dominance['ci_low']:.4f}, {dominance['ci_high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Adjacent Declines",
            "",
            "| Interval | Strong sign bracket | Dominance decline (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for item in result["adjacent_declines"]:
        decline = item["dominance_decline"]
        lines.append(
            f"| {item['interval']} | {item['strong']} | {decline['mean']:.4f} [{decline['ci_low']:.4f}, {decline['ci_high']:.4f}] |"
        )
    selected = result["selected_boundary"]
    decline = selected["dominance_decline"]
    lines.extend(
        [
            "",
            "## Conditional Boundary Selection",
            "",
            f"- Frozen-rule selection: `{selected['interval']}` (`{selected['strength']}`).",
            f"- Paired dominance decline: `{decline['mean']:.6f}`, CI `[{decline['ci_low']:.6f}, {decline['ci_high']:.6f}]`.",
            f"- Monotonicity: `{result['monotonicity']}`.",
            f"- Actionable for confirmation: `{result['selection_actionable_for_confirmation']}`.",
            f"- Claim status: `{result['claim_status']}`.",
            "- A failed integrity gate makes this selection technically inconclusive under the frozen protocol.",
            "",
            "## Endpoint Joint Controls",
            "",
        ]
    )
    for layer, item in result["joint_controls"].items():
        lines.append(
            f"- L{layer}: original-answer agreement `{item['original_reference_agreement']:.4f}`, parse `{item['parse_rate']:.4f}`."
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-input", type=Path, required=True)
    parser.add_argument("--reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.scan_input), load_json(args.reference_input), args.seed, args.resamples
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
