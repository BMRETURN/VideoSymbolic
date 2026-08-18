#!/usr/bin/env python3
"""Analyze the preregistered Qwen3-VL-32B residual handoff boundary scan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h112_necessity import condition_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


ANCHORS = [44, 63]
SCANNED = [48, 52, 56, 60]


def _condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def _validate_run(result: dict[str, Any], layers: list[int]) -> None:
    if result.get("surface") != "decoder_layer_input_residual":
        raise ValueError("Unexpected intervention surface")
    if result.get("failures"):
        raise ValueError(f"Boundary-scan failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != 24 or int(result.get("num_groups", 0)) != 24:
        raise ValueError("Boundary scan must contain 24 complete groups")
    if list(result.get("layers", [])) != layers or not result.get("core_only"):
        raise ValueError("Run does not match the frozen core-only layer set")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A residual hook did not patch exactly once")
    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    if group_ids != [f"binding_{index:04d}" for index in range(24)]:
        raise ValueError("H1.16 may use only binding_0000 through binding_0023")


def analyze(
    anchor_result: dict[str, Any], scan_result: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    anchor_layers = list(anchor_result.get("layers", []))
    if anchor_layers != [28, 44, 63]:
        raise ValueError("Expected the frozen H1.15 anchor run")
    _validate_run(anchor_result, anchor_layers)
    _validate_run(scan_result, SCANNED)

    group_ids = [f"binding_{index:04d}" for index in range(24)]
    rows = [row for row in anchor_result["rows"] if int(row["layer"]) in ANCHORS]
    rows.extend(scan_result["rows"])
    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in rows}
    layers = [44, 48, 52, 56, 60, 63]
    profiles: dict[str, dict[str, Any]] = {}
    dominance_vectors: dict[int, np.ndarray] = {}
    for offset, layer in enumerate(layers):
        profile: dict[str, Any] = {}
        region_vectors: dict[str, np.ndarray] = {}
        for region in ("video_all", "post_video_text", "full_sequence"):
            condition = _condition(layer, region)
            condition_rows = [lookup[(group_id, condition)] for group_id in group_ids]
            harm = np.array(
                [int(row["baseline_correct"]) - int(row["patched_correct"]) for row in condition_rows],
                dtype=np.float64,
            )
            region_vectors[region] = harm
            summary = condition_summary(condition_rows)
            summary["harm_ci"] = bootstrap_mean_ci(harm, seed + offset * 10, resamples)
            summary["transient_reference_agreement"] = sum(
                bool(row["matches_transient_reference"]) for row in condition_rows
            ) / len(condition_rows)
            profile[region] = summary
        dominance = region_vectors["video_all"] - region_vectors["post_video_text"]
        dominance_vectors[layer] = dominance
        profile["video_minus_text_harm"] = bootstrap_mean_ci(
            dominance, seed + offset * 10 + 1, resamples
        )
        profiles[str(layer)] = profile

    full_reachability = all(
        profiles[str(layer)]["full_sequence"]["transient_reference_agreement"] == 1.0
        and profiles[str(layer)]["full_sequence"]["parsed_rate"] >= 0.95
        for layer in layers
    )
    video_harms = [profiles[str(layer)]["video_all"]["net_harm"] for layer in layers]
    text_harms = [profiles[str(layer)]["post_video_text"]["net_harm"] for layer in layers]
    video_nonincreasing = all(left >= right for left, right in zip(video_harms, video_harms[1:]))
    text_nondecreasing = all(left <= right for left, right in zip(text_harms, text_harms[1:]))
    first_text_dominant = next(
        (layer for layer in layers if text_harms[layers.index(layer)] > video_harms[layers.index(layer)]),
        None,
    )
    last_video_dominant = next(
        (
            layer
            for layer in reversed(layers)
            if video_harms[layers.index(layer)] > text_harms[layers.index(layer)]
        ),
        None,
    )
    boundary_change = None
    if first_text_dominant is not None and last_video_dominant is not None:
        boundary_change = bootstrap_mean_ci(
            dominance_vectors[last_video_dominant] - dominance_vectors[first_text_dominant],
            seed + 100,
            resamples,
        )
    return {
        "num_groups": len(group_ids),
        "layers": layers,
        "anchor_layers": ANCHORS,
        "scanned_layers": SCANNED,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "full_sequence_reachability": full_reachability,
        "layer_profiles": profiles,
        "monotonicity": {
            "video_harm_nonincreasing": video_nonincreasing,
            "text_harm_nondecreasing": text_nondecreasing,
            "both": video_nonincreasing and text_nondecreasing,
        },
        "candidate_boundary": {
            "last_video_dominant_layer": last_video_dominant,
            "first_text_dominant_layer": first_text_dominant,
            "interval": (
                f"(L{last_video_dominant}, L{first_text_dominant}]"
                if first_text_dominant is not None and last_video_dominant is not None
                else "unresolved"
            ),
            "dominance_change": boundary_change,
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# H1.16 Qwen3-VL-32B Handoff Boundary Scan",
        "",
        "## Integrity",
        "",
        f"- Discovery groups: `{result['num_groups']}`; scanned layers: `{result['scanned_layers']}`.",
        f"- Full-sequence reachability across all anchors/scanned layers: `{result['full_sequence_reachability']}`.",
        "",
        "## Layer Profile",
        "",
        "| Layer | Video harm (95% CI) | Text harm (95% CI) | Video agreement | Text agreement | Dominance (video-text, 95% CI) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for layer in result["layers"]:
        profile = result["layer_profiles"][str(layer)]
        video = profile["video_all"]
        text = profile["post_video_text"]
        vci = video["harm_ci"]
        tci = text["harm_ci"]
        dominance = profile["video_minus_text_harm"]
        lines.append(
            f"| {layer} | {video['net_harm']:.4f} [{vci['ci_low']:.4f}, {vci['ci_high']:.4f}] | {text['net_harm']:.4f} [{tci['ci_low']:.4f}, {tci['ci_high']:.4f}] | {video['transient_reference_agreement']:.3f} | {text['transient_reference_agreement']:.3f} | {dominance['mean']:.4f} [{dominance['ci_low']:.4f}, {dominance['ci_high']:.4f}] |"
        )
    boundary = result["candidate_boundary"]
    lines.extend(
        [
            "",
            "## Candidate Boundary",
            "",
            f"- Interval: `{boundary['interval']}`.",
            f"- Video harm nonincreasing: `{result['monotonicity']['video_harm_nonincreasing']}`.",
            f"- Text harm nondecreasing: `{result['monotonicity']['text_harm_nondecreasing']}`.",
        ]
    )
    if boundary["dominance_change"] is not None:
        change = boundary["dominance_change"]
        lines.append(
            f"- Dominance change across interval: `{change['mean']:.6f}`, CI `[{change['ci_low']:.6f}, {change['ci_high']:.6f}]`."
        )
    lines.extend(
        [
            "- This boundary is exploratory. Its selected neighborhood requires a new-seed confirmation.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor-input", type=Path, required=True)
    parser.add_argument("--scan-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.anchor_input), load_json(args.scan_input), args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
