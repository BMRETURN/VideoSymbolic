#!/usr/bin/env python3
"""Analyze Qwen3-VL-2B full-depth handoff and coherence discovery."""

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
from probe_h57_qwen3_2b_depth_scan import LAYERS, N, REGIONS


def condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def analyze(
    probe: dict[str, Any],
    h53_reference: dict[str, Any],
    h54_reference: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if probe.get("profile") != "h57_qwen3_2b_depth_scan":
        raise ValueError("Unexpected H5.7 probe profile")
    if probe.get("model") != "qwen3_vl_2b_instruct" or probe.get("failures"):
        raise ValueError("Invalid H5.7 model or probe failures")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.7 requires all 100 groups")
    if int(probe.get("num_unique_videos", 0)) != N:
        raise ValueError("H5.7 requires 100 unique videos")
    if list(probe.get("layers", [])) != LAYERS:
        raise ValueError("H5.7 layer grid differs from the frozen protocol")
    if probe.get("surface") != "decoder_layer_input_residual" or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("H5.7 intervention surface or alpha is invalid")

    baseline_lookup = {str(row["qa_id"]): row for row in probe["baseline_rows"]}
    reference_32b = {str(row["qa_id"]): row for row in h53_reference["baseline_rows"]}
    reference_8b = {str(row["qa_id"]): row for row in h54_reference["baseline_rows"]}
    if len(baseline_lookup) != N or set(baseline_lookup) != set(reference_32b):
        raise ValueError("H5.7/H5.3 baseline identities are incomplete")
    if set(baseline_lookup) != set(reference_8b):
        raise ValueError("H5.7/H5.4 baseline identities are incomplete")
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
        baseline_lookup[qa_id][key] == reference_32b[qa_id][key]
        for qa_id in baseline_lookup
        for key in identity_keys
    )
    stratum_counts = Counter(
        (str(row["question_type"]), str(row["dimension"]))
        for row in baseline_lookup.values()
    )
    expected_strata = {(question_type, dimension) for question_type in FORMATS for dimension in DIMENSIONS}
    if set(stratum_counts) != expected_strata or set(stratum_counts.values()) != {10}:
        raise ValueError("H5.7 stimulus balance audit failed")

    qa_ids = sorted(baseline_lookup)
    sensitive_ids = [qa_id for qa_id in qa_ids if baseline_lookup[qa_id]["reversal_sensitive"]]
    sensitive_rows = [baseline_lookup[qa_id] for qa_id in sensitive_ids]
    expected_conditions = {
        condition(layer, region) for layer in LAYERS for region in REGIONS
    }
    lookup = {(str(row["qa_id"]), str(row["condition"])): row for row in probe["rows"]}
    if set(lookup) != {
        (qa_id, name) for qa_id in sensitive_ids for name in expected_conditions
    }:
        raise ValueError("H5.7 sensitive intervention grid is incomplete or duplicated")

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
    behavioral_gates = {
        "baseline_completion_and_parse": bool(original_parse >= 0.95 and reversed_parse >= 0.95),
        "reversal_sensitive_n_ge_15": len(sensitive_ids) >= 15,
        "reversal_sensitive_breadth": bool(
            len(sensitive_dimensions) >= 4 and set(sensitive_formats) == {"binary", "mc"}
        ),
        "fixed_stimulus_identity": identity_valid,
    }
    behavioral_gates["all_behavioral_gates"] = all(behavioral_gates.values())

    vectors: dict[int, dict[str, np.ndarray]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for offset, layer in enumerate(LAYERS):
        layer_vectors = {}
        profile = {}
        for region_index, region in enumerate(REGIONS):
            rows = [lookup[(qa_id, condition(layer, region))] for qa_id in sensitive_ids]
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
        incompatible_ids = [sensitive_ids[index] for index in incompatible_indices]
        incompatible_rows = [baseline_lookup[qa_id] for qa_id in incompatible_ids]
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
        for layer in LAYERS
    )
    integrity_gates = {
        "complete_zero_failure_single_hook": bool(hook_valid),
        "layout_and_shape_preserved": bool(layout_valid),
        "all_interventions_parse": bool(patched_parse >= 0.95),
        "joint_reachability": joint_reachability,
        "behavioral_gate": behavioral_gates["all_behavioral_gates"],
    }
    integrity_gates["all_gates"] = all(integrity_gates.values())

    adjacent = []
    for offset, (left, right) in enumerate(zip(LAYERS, LAYERS[1:])):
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
    selected_boundary = max(
        strong_candidates or adjacent,
        key=lambda item: (item["dominance_decline"]["mean"], -item["left"]),
    )
    selected_boundary = {
        **selected_boundary,
        "strength": "strong" if strong_candidates else "weak",
        "actionable": integrity_gates["all_gates"],
    }

    eligible_coherence = []
    for layer in LAYERS:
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
            "actionable": integrity_gates["all_gates"],
        }

    dominance_rates = [profiles[str(layer)]["video_minus_text"]["mean"] for layer in LAYERS]
    video_dominant = [layer for layer in LAYERS if profiles[str(layer)]["video_minus_text"]["mean"] >= 0.20]
    text_dominant = [layer for layer in LAYERS if profiles[str(layer)]["video_minus_text"]["mean"] <= -0.20]
    deepest_video = max(video_dominant) if video_dominant else None
    first_text = min(text_dominant) if text_dominant else None
    coherence_layer = selected_coherence["layer"] if selected_coherence else None
    directional_consistency = bool(
        integrity_gates["all_gates"]
        and first_text is not None
        and coherence_layer is not None
        and first_text / 28 <= 19 / 36
        and coherence_layer / 28 <= 16 / 36
    )

    original_correct = np.array(
        [int(baseline_lookup[qa_id]["original_correct"]) for qa_id in qa_ids], dtype=np.float64
    )
    reversed_correct = np.array(
        [int(baseline_lookup[qa_id]["reversed_correct_on_original_label"]) for qa_id in qa_ids],
        dtype=np.float64,
    )
    sensitivity_2b = np.array(
        [int(baseline_lookup[qa_id]["reversal_sensitive"]) for qa_id in qa_ids], dtype=np.float64
    )
    sensitive_sets = {
        "2b": set(sensitive_ids),
        "8b": {qa_id for qa_id in qa_ids if reference_8b[qa_id]["reversal_sensitive"]},
        "32b": {qa_id for qa_id in qa_ids if reference_32b[qa_id]["reversal_sensitive"]},
    }
    cross_model = {
        "sensitive_n": {key: len(value) for key, value in sensitive_sets.items()},
        "sensitive_jaccard_2b_8b": _jaccard(sensitive_sets["2b"], sensitive_sets["8b"]),
        "sensitive_jaccard_2b_32b": _jaccard(sensitive_sets["2b"], sensitive_sets["32b"]),
        "original_answer_agreement_2b_8b": _rate(
            [baseline_lookup[q]["original_parsed"] == reference_8b[q]["original_parsed"] for q in qa_ids]
        ),
        "original_answer_agreement_2b_32b": _rate(
            [baseline_lookup[q]["original_parsed"] == reference_32b[q]["original_parsed"] for q in qa_ids]
        ),
        "reversed_answer_agreement_2b_8b": _rate(
            [baseline_lookup[q]["reversed_parsed"] == reference_8b[q]["reversed_parsed"] for q in qa_ids]
        ),
        "reversed_answer_agreement_2b_32b": _rate(
            [baseline_lookup[q]["reversed_parsed"] == reference_32b[q]["reversed_parsed"] for q in qa_ids]
        ),
    }
    return {
        "num_groups": N,
        "model": "Qwen3-VL-2B-Instruct",
        "layers": LAYERS,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "behavioral_gates": behavioral_gates,
        "integrity_gates": integrity_gates,
        "behavior": {
            "original_parse_rate": original_parse,
            "reversed_parse_rate": reversed_parse,
            "original_accuracy": float(original_correct.mean()),
            "reversed_accuracy_on_original_label": float(reversed_correct.mean()),
            "paired_accuracy_change_reversed_minus_original": bootstrap_mean_ci(
                reversed_correct - original_correct, seed + 500, resamples
            ),
            "answer_instability": bootstrap_mean_ci(sensitivity_2b, seed + 501, resamples),
        },
        "reversal_sensitive": {
            "n": len(sensitive_ids),
            "qa_ids": sensitive_ids,
            "dimensions": sensitive_dimensions,
            "formats": sensitive_formats,
        },
        "layer_profiles": profiles,
        "adjacent_declines": adjacent,
        "selected_boundary": selected_boundary,
        "selected_coherence_zone": selected_coherence,
        "dominance_nonincreasing": all(
            left >= right for left, right in zip(dominance_rates, dominance_rates[1:])
        ),
        "scale_direction_audit": {
            "deepest_video_dominant_layer": deepest_video,
            "deepest_video_dominant_fraction": deepest_video / 28 if deepest_video is not None else None,
            "first_text_dominant_layer": first_text,
            "first_text_dominant_fraction": first_text / 28 if first_text is not None else None,
            "selected_coherence_layer": coherence_layer,
            "selected_coherence_fraction": coherence_layer / 28 if coherence_layer is not None else None,
            "eight_b_reference": {"coherence_fraction": 16 / 36, "text_fraction": 19 / 36},
            "directional_prediction_consistent": directional_consistency,
            "status": "exploratory_requires_h58_confirmation",
        },
        "cross_model_exploratory": cross_model,
        "claim_status": (
            "discovery_only_requires_independent_confirmation"
            if integrity_gates["all_gates"]
            else "technical_or_behavioral_gate_failed_non_actionable"
        ),
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.7 Qwen3-VL-2B Full-Depth Handoff Scan",
        "",
        "## Execution",
        "",
        f"- Fixed videos: `{result['num_groups']}`; reversal-sensitive: `{sensitive['n']}`.",
        f"- Sensitive breadth: `{len(sensitive['dimensions'])}` dimensions, formats `{sensitive['formats']}`.",
        f"- All integrity gates: `{result['integrity_gates']['all_gates']}`.",
        f"- Original/reversed accuracy: `{behavior['original_accuracy']:.3f}/{behavior['reversed_accuracy_on_original_label']:.3f}`; instability `{behavior['answer_instability']['mean']:.3f}`.",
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
            f"- Boundary: `{boundary['interval']}` (`{boundary['strength']}`), decline `{decline['mean']:.6f}`, CI `[{decline['ci_low']:.6f}, {decline['ci_high']:.6f}]`; actionable `{boundary['actionable']}`.",
            f"- Dominance nonincreasing: `{result['dominance_nonincreasing']}`.",
        ]
    )
    coherence = result["selected_coherence_zone"]
    if coherence is None:
        lines.append("- Coherence zone: `unresolved`; no layer passed the frozen activation gate.")
    else:
        lines.append(
            f"- Coherence zone: `L{coherence['layer']}`; gain `{coherence['gain']['mean']:.6f}`, CI `[{coherence['gain']['ci_low']:.6f}, {coherence['gain']['ci_high']:.6f}]`; incompatible `{coherence['incompatible']['n']}`; actionable `{coherence['actionable']}`."
        )
    scale = result["scale_direction_audit"]
    lines.extend(
        [
            "",
            "## Scale-Direction Audit",
            "",
            f"- Deepest video-dominant / first text-dominant / coherence layers: `{scale['deepest_video_dominant_layer']}` / `{scale['first_text_dominant_layer']}` / `{scale['selected_coherence_layer']}`.",
            f"- Simple larger-is-later direction consistent: `{scale['directional_prediction_consistent']}` (exploratory).",
            "- Any selected chain requires frozen H5.8 confirmation on the independent H5.1 videos.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--h53-reference-input", type=Path, required=True)
    parser.add_argument("--h54-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.input),
        load_json(args.h53_reference_input),
        load_json(args.h54_reference_input),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
