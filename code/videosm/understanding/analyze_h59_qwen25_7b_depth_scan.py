#!/usr/bin/env python3
"""Analyze Qwen2.5-VL-7B cross-generation handoff discovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import analyze_h57_qwen3_2b_depth_scan as h57
from analyze_h19_generation_rescue import load_json
from probe_h59_qwen25_7b_depth_scan import LAYERS, N


def analyze(
    probe: dict[str, Any],
    h53_reference: dict[str, Any],
    h54_reference: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if probe.get("profile") != "h59_qwen25_7b_depth_scan":
        raise ValueError("Unexpected H5.9 probe profile")
    if probe.get("model") != "qwen2_5_vl" or probe.get("failures"):
        raise ValueError("Invalid H5.9 model or probe failures")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H5.9 requires all 100 groups")
    if list(probe.get("layers", [])) != LAYERS:
        raise ValueError("H5.9 layer grid differs from the frozen protocol")

    transformed = {
        **probe,
        "profile": "h57_qwen3_2b_depth_scan",
        "model": "qwen3_vl_2b_instruct",
    }
    previous_layers = h57.LAYERS
    h57.LAYERS = LAYERS
    try:
        base = h57.analyze(transformed, h53_reference, h54_reference, seed, resamples)
    finally:
        h57.LAYERS = previous_layers

    deepest_video = max(
        (
            layer
            for layer in LAYERS
            if base["layer_profiles"][str(layer)]["video_minus_text"]["mean"] >= 0.20
        ),
        default=None,
    )
    first_text = min(
        (
            layer
            for layer in LAYERS
            if base["layer_profiles"][str(layer)]["video_minus_text"]["mean"] <= -0.20
        ),
        default=None,
    )
    coherence = base["selected_coherence_zone"]
    cross_generation_candidate = bool(
        base["integrity_gates"]["all_gates"]
        and deepest_video is not None
        and first_text is not None
        and deepest_video < first_text
        and coherence is not None
        and coherence["actionable"]
    )
    return {
        **base,
        "model": "Qwen2.5-VL-7B-Instruct",
        "cross_generation_audit": {
            "deepest_video_dominant_layer": deepest_video,
            "deepest_video_dominant_fraction": deepest_video / 28 if deepest_video is not None else None,
            "first_text_dominant_layer": first_text,
            "first_text_dominant_fraction": first_text / 28 if first_text is not None else None,
            "selected_coherence_layer": coherence["layer"] if coherence else None,
            "selected_coherence_fraction": coherence["layer"] / 28 if coherence else None,
            "cross_generation_mechanism_candidate": cross_generation_candidate,
            "status": "discovery_only_requires_h510_confirmation",
        },
        "claim_status": (
            "cross_generation_candidate_requires_independent_confirmation"
            if cross_generation_candidate
            else base["claim_status"]
        ),
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    sensitive = result["reversal_sensitive"]
    lines = [
        "# H5.9 Qwen2.5-VL-7B Cross-Generation Handoff Scan",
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
    audit = result["cross_generation_audit"]
    lines.extend(
        [
            "",
            "## Cross-Generation Audit",
            "",
            f"- Deepest video-dominant / first text-dominant / coherence layers: `{audit['deepest_video_dominant_layer']}` / `{audit['first_text_dominant_layer']}` / `{audit['selected_coherence_layer']}`.",
            f"- Cross-generation mechanism candidate: `{audit['cross_generation_mechanism_candidate']}`.",
            "- Discovery-only: any cross-generation claim requires H5.10 confirmation on H5.1.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--h53-reference-input", type=Path, required=True)
    parser.add_argument("--h54-reference-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261002)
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
