#!/usr/bin/env python3
"""Analyze H1.17 L48 joint-region coherence restoration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


VIDEO = "l48_video_all"
TEXT = "l48_post_video_text"
FULL = "l48_full_sequence"
PREFIX = "l48_pre_video_context"
JOINT = "l48_video_and_downstream"


def analyze(
    existing: dict[str, Any], coherence: dict[str, Any], seed: int, resamples: int
) -> dict[str, Any]:
    if coherence.get("profile") != "h117_l48_coherence":
        raise ValueError("Unexpected coherence profile")
    if coherence.get("failures") or existing.get("failures"):
        raise ValueError("Probe failures are present")
    if int(coherence.get("num_completed_groups", 0)) != 48:
        raise ValueError("H1.17 coherence probe is incomplete")
    if int(existing.get("num_completed_groups", 0)) != 48:
        raise ValueError("H1.16b reference run is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in coherence["rows"]):
        raise ValueError("A coherence hook did not patch exactly once")
    group_ids = [f"binding_{index:04d}" for index in range(48)]
    if sorted({str(row["group_id"]) for row in coherence["rows"]}) != group_ids:
        raise ValueError("Unexpected H1.17 group IDs")
    existing_lookup = {
        (str(row["group_id"]), str(row["condition"])): row for row in existing["rows"]
    }
    coherence_lookup = {
        (str(row["group_id"]), str(row["condition"])): row for row in coherence["rows"]
    }
    required_existing = {VIDEO, TEXT, FULL}
    required_new = {PREFIX, JOINT}
    if not all((group_id, condition) in existing_lookup for group_id in group_ids for condition in required_existing):
        raise ValueError("Missing H1.16b reference condition")
    if not all((group_id, condition) in coherence_lookup for group_id in group_ids for condition in required_new):
        raise ValueError("Missing H1.17 coherence condition")

    partial_best = np.array(
        [
            int(
                bool(existing_lookup[(group_id, VIDEO)]["matches_transient_reference"])
                or bool(existing_lookup[(group_id, TEXT)]["matches_transient_reference"])
            )
            for group_id in group_ids
        ],
        dtype=np.float64,
    )
    joint_match = np.array(
        [int(coherence_lookup[(group_id, JOINT)]["matches_transient_reference"]) for group_id in group_ids],
        dtype=np.float64,
    )
    restoration = bootstrap_mean_ci(joint_match - partial_best, seed, resamples)
    prefix_rows = [coherence_lookup[(group_id, PREFIX)] for group_id in group_ids]
    joint_rows = [coherence_lookup[(group_id, JOINT)] for group_id in group_ids]
    gray_group_ids = [
        group_id
        for group_id in group_ids
        if str(existing_lookup[(group_id, VIDEO)]["patched_text"]).strip().lower() == "gray"
        and str(existing_lookup[(group_id, TEXT)]["patched_text"]).strip().lower() == "gray"
    ]
    if len(gray_group_ids) != 5:
        raise ValueError(f"Expected five frozen gray groups, found {len(gray_group_ids)}")
    gray_resolution = all(
        coherence_lookup[(group_id, JOINT)]["matches_transient_reference"]
        and coherence_lookup[(group_id, PREFIX)]["matches_persistent_baseline"]
        for group_id in gray_group_ids
    )
    prefix_preserved = sum(bool(row["matches_persistent_baseline"]) for row in prefix_rows) / 48
    prefix_off_palette = sum(bool(row["off_palette"]) for row in prefix_rows)
    joint_agreement = sum(bool(row["matches_transient_reference"]) for row in joint_rows) / 48
    joint_parse_rate = sum(bool(row["patched_parsed"]) for row in joint_rows) / 48
    prefix_max_abs = max(float(row["pre_video_max_abs_diff"]) for row in prefix_rows)
    partition_valid = all(
        int(coherence_lookup[(group_id, PREFIX)]["num_positions"])
        + int(coherence_lookup[(group_id, JOINT)]["num_positions"])
        == int(coherence_lookup[(group_id, JOINT)]["sequence_length"])
        for group_id in group_ids
    )
    endpoints = {
        "causal_prefix_negative_control": bool(
            prefix_preserved >= 0.95 and prefix_off_palette == 0
        ),
        "joint_region_reachability": bool(joint_agreement == 1.0 and joint_parse_rate >= 0.95),
        "coherence_restoration": bool(
            restoration["mean"] >= 0.05 and restoration["ci_low"] > 0
        ),
        "gray_case_resolution": bool(gray_resolution),
        "prefix_invariance": bool(prefix_max_abs <= 1e-6 and partition_valid),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "gray_group_ids": gray_group_ids,
        "rates": {
            "best_partial_transient_agreement": float(partial_best.mean()),
            "joint_transient_agreement": joint_agreement,
            "joint_parse_rate": joint_parse_rate,
            "prefix_persistent_agreement": prefix_preserved,
            "prefix_off_palette_count": prefix_off_palette,
        },
        "coherence_restoration_contrast": restoration,
        "prefix_max_abs_diff": prefix_max_abs,
        "partition_valid": partition_valid,
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    rates = result["rates"]
    contrast = result["coherence_restoration_contrast"]
    lines = [
        "# H1.17 L48 Cross-Region Coherence Restoration",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Evidence |",
        "|---|---:|---|",
        f"| Causal-prefix negative control | {result['endpoints']['causal_prefix_negative_control']} | persistent agreement={rates['prefix_persistent_agreement']:.4f}; off-palette={rates['prefix_off_palette_count']} |",
        f"| Joint-region reachability | {result['endpoints']['joint_region_reachability']} | transient agreement={rates['joint_transient_agreement']:.4f}; parsed={rates['joint_parse_rate']:.4f} |",
        f"| Coherence restoration | {result['endpoints']['coherence_restoration']} | joint-minus-best-partial={contrast['mean']:.6f}, CI=[{contrast['ci_low']:.6f}, {contrast['ci_high']:.6f}] |",
        f"| Frozen gray-case resolution | {result['endpoints']['gray_case_resolution']} | resolved={len(result['gray_group_ids'])}/{len(result['gray_group_ids'])} |",
        f"| Prefix invariance | {result['endpoints']['prefix_invariance']} | max_abs_diff={result['prefix_max_abs_diff']:.3g}; partition_valid={result['partition_valid']} |",
        f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a |",
        "",
        "## Interpretation Guardrail",
        "",
        f"- Best partial-region transient agreement: `{rates['best_partial_transient_agreement']:.4f}`.",
        f"- Joint video-and-downstream agreement: `{rates['joint_transient_agreement']:.4f}`.",
        "- A positive result supports coherence restoration for this new intervention. The five gray cases remain a discovered subset and require independent color-balanced replication.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing-input", type=Path, required=True)
    parser.add_argument("--coherence-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.existing_input), load_json(args.coherence_input), args.seed, args.resamples
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
