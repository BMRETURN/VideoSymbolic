#!/usr/bin/env python3
"""Analyze the independent directed-color-balanced L48 coherence replication."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h115_scale_behavior import load_jsonl, paired_model_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


N = 60
VIDEO = "l48_video_all"
TEXT = "l48_post_video_text"
PREFIX = "l48_pre_video_context"
JOINT = "l48_video_and_downstream"
CONDITIONS = {VIDEO, TEXT, PREFIX, JOINT}


def display_answer(row: dict[str, Any], parsed_key: str, text_key: str) -> str:
    parsed = str(row.get(parsed_key, "")).strip()
    if parsed:
        return parsed
    raw = str(row.get(text_key, "")).strip()
    return f"{raw} (off-palette)" if raw else "(unparsed)"


def analyze(
    transient_predictions: list[dict[str, Any]],
    persistent_predictions: list[dict[str, Any]],
    probe: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    behavior = paired_model_summary(transient_predictions, persistent_predictions, expected_n=N)
    if probe.get("profile") != "h117b_color_balanced_coherence":
        raise ValueError("Unexpected probe profile")
    if probe.get("failures"):
        raise ValueError(f"Probe failures are present: {probe['failures']}")
    if int(probe.get("num_groups", 0)) != N or int(probe.get("num_completed_groups", 0)) != N:
        raise ValueError("H1.17b probe must contain all 60 groups")
    if int(probe.get("layer", -1)) != 48 or float(probe.get("alpha", -1)) != 1.0:
        raise ValueError("Probe does not match the frozen L48 alpha=1 design")
    if any(int(row.get("hook_patches", 0)) != 1 for row in probe["rows"]):
        raise ValueError("A probe hook did not patch exactly once")

    group_ids = [f"binding_{index:04d}" for index in range(N)]
    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in probe["rows"]}
    if set(lookup) != {(group_id, condition) for group_id in group_ids for condition in CONDITIONS}:
        raise ValueError("Probe group/condition grid is incomplete or unexpected")

    metadata = [lookup[(group_id, VIDEO)] for group_id in group_ids]
    target_counts = Counter(str(row["target_color"]) for row in metadata)
    distractor_counts = Counter(str(row["distractor_color"]) for row in metadata)
    relation_counts = Counter(str(row["color_relation"]) for row in metadata)
    data_balance_valid = bool(
        len(target_counts) == 6
        and set(target_counts.values()) == {10}
        and len(distractor_counts) == 6
        and set(distractor_counts.values()) == {10}
        and len(relation_counts) == 30
        and set(relation_counts.values()) == {2}
    )
    if not data_balance_valid:
        raise ValueError("Directed color relation balance audit failed")

    partial_best = np.array(
        [
            int(
                bool(lookup[(group_id, VIDEO)]["matches_transient_reference"])
                or bool(lookup[(group_id, TEXT)]["matches_transient_reference"])
            )
            for group_id in group_ids
        ],
        dtype=np.float64,
    )
    joint_match = np.array(
        [int(lookup[(group_id, JOINT)]["matches_transient_reference"]) for group_id in group_ids],
        dtype=np.float64,
    )
    incompatible_ids = [group_ids[index] for index in np.flatnonzero(partial_best == 0)]
    incompatible_targets = sorted(
        {str(lookup[(group_id, VIDEO)]["target_color"]) for group_id in incompatible_ids}
    )
    incompatible_relations = sorted(
        {str(lookup[(group_id, VIDEO)]["color_relation"]) for group_id in incompatible_ids}
    )
    resolved_ids = [
        group_id
        for group_id in incompatible_ids
        if bool(lookup[(group_id, JOINT)]["matches_transient_reference"])
    ]
    resolved_targets = sorted(
        {str(lookup[(group_id, VIDEO)]["target_color"]) for group_id in resolved_ids}
    )
    resolved_relations = sorted(
        {str(lookup[(group_id, VIDEO)]["color_relation"]) for group_id in resolved_ids}
    )
    interpretability_gate = bool(
        len(incompatible_ids) >= 4
        and len(incompatible_targets) >= 2
        and len(incompatible_relations) >= 2
    )
    restoration = bootstrap_mean_ci(joint_match - partial_best, seed, resamples)
    resolution_rate = len(resolved_ids) / len(incompatible_ids) if incompatible_ids else 0.0
    prefix_rows = [lookup[(group_id, PREFIX)] for group_id in group_ids]
    joint_rows = [lookup[(group_id, JOINT)] for group_id in group_ids]
    prefix_persistent = sum(bool(row["matches_persistent_baseline"]) for row in prefix_rows) / N
    prefix_off_palette = sum(bool(row["off_palette"]) for row in prefix_rows)
    prefix_max_abs = max(float(row["prefix_max_abs_diff"]) for row in prefix_rows)
    joint_rate = float(joint_match.mean())
    joint_parse = sum(bool(row["patched_parsed"]) for row in joint_rows) / N

    endpoints = {
        "joint_reachability": bool(joint_rate == 1.0 and joint_parse >= 0.95),
        "coherence_restoration": bool(restoration["mean"] >= 0.05 and restoration["ci_low"] > 0),
        "incompatibility_resolution": bool(resolution_rate >= 0.90),
        "color_relation_breadth": bool(len(resolved_targets) >= 2 and len(resolved_relations) >= 2),
        "prefix_negative_control": bool(
            prefix_persistent >= 0.95 and prefix_off_palette == 0 and prefix_max_abs <= 1e-6
        ),
    }
    behavior_gate = bool(behavior["gates"]["all_behavior_gates"])
    endpoints["all_confirmatory"] = bool(
        behavior_gate and interpretability_gate and all(endpoints.values())
    )
    incompatible_details = []
    for group_id in incompatible_ids:
        video = lookup[(group_id, VIDEO)]
        text = lookup[(group_id, TEXT)]
        joint = lookup[(group_id, JOINT)]
        incompatible_details.append(
            {
                "group_id": group_id,
                "target_color": video["target_color"],
                "distractor_color": video["distractor_color"],
                "color_relation": video["color_relation"],
                "persistent_answer": display_answer(video, "baseline_parsed", "baseline_text"),
                "transient_answer": display_answer(
                    video, "transient_reference_parsed", "transient_reference_text"
                ),
                "video_patch_answer": display_answer(video, "patched_parsed", "patched_text"),
                "text_patch_answer": display_answer(text, "patched_parsed", "patched_text"),
                "joint_patch_answer": display_answer(joint, "patched_parsed", "patched_text"),
                "resolved": bool(joint["matches_transient_reference"]),
            }
        )
    return {
        "num_groups": N,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "data_balance": {
            "valid": data_balance_valid,
            "target_counts": dict(sorted(target_counts.items())),
            "distractor_counts": dict(sorted(distractor_counts.items())),
            "num_directed_relations": len(relation_counts),
            "observations_per_relation": sorted(set(relation_counts.values())),
        },
        "behavior": behavior,
        "interpretability_gate": {
            "passed": interpretability_gate,
            "num_incompatible": len(incompatible_ids),
            "target_colors": incompatible_targets,
            "directed_relations": incompatible_relations,
        },
        "rates": {
            "best_partial_transient_agreement": float(partial_best.mean()),
            "joint_transient_agreement": joint_rate,
            "joint_parse_rate": joint_parse,
            "incompatibility_resolution_rate": resolution_rate,
            "prefix_persistent_agreement": prefix_persistent,
            "prefix_off_palette_count": prefix_off_palette,
        },
        "coherence_restoration_contrast": restoration,
        "resolved_target_colors": resolved_targets,
        "resolved_directed_relations": resolved_relations,
        "prefix_max_abs_diff": prefix_max_abs,
        "incompatible_details": incompatible_details,
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    attr = result["behavior"]["attribute_tracking"]
    gate = result["interpretability_gate"]
    rates = result["rates"]
    contrast = result["coherence_restoration_contrast"]
    lines = [
        "# H1.17b Independent Color-Balanced Coherence Replication",
        "",
        "## Gates",
        "",
        f"- Data balance valid: `{result['data_balance']['valid']}`; directed relations: `{result['data_balance']['num_directed_relations']}`, observations each: `{result['data_balance']['observations_per_relation']}`.",
        f"- Behavior attribute: `{attr['transient_correct']}/{attr['n']} -> {attr['persistent_correct']}/{attr['n']}`; behavior gate: `{result['behavior']['gates']['all_behavior_gates']}`.",
        f"- Interpretability: `{gate['num_incompatible']}` incompatible groups over `{len(gate['target_colors'])}` target colors and `{len(gate['directed_relations'])}` relations; passed: `{gate['passed']}`.",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Evidence |",
        "|---|---:|---|",
        f"| Joint reachability | {result['endpoints']['joint_reachability']} | transient agreement={rates['joint_transient_agreement']:.4f}; parse={rates['joint_parse_rate']:.4f} |",
        f"| Coherence restoration | {result['endpoints']['coherence_restoration']} | joint-minus-best-partial={contrast['mean']:.6f}, CI=[{contrast['ci_low']:.6f}, {contrast['ci_high']:.6f}] |",
        f"| Incompatibility resolution | {result['endpoints']['incompatibility_resolution']} | rate={rates['incompatibility_resolution_rate']:.4f} |",
        f"| Color-relation breadth | {result['endpoints']['color_relation_breadth']} | targets={len(result['resolved_target_colors'])}; relations={len(result['resolved_directed_relations'])} |",
        f"| Prefix negative control | {result['endpoints']['prefix_negative_control']} | persistent={rates['prefix_persistent_agreement']:.4f}; off-palette={rates['prefix_off_palette_count']}; max diff={result['prefix_max_abs_diff']:.3g} |",
        f"| All confirmatory | {result['endpoints']['all_confirmatory']} | includes both gates |",
        "",
        "## Incompatible Groups",
        "",
        "| Group | Relation | Persistent | Transient | Video patch | Text patch | Joint | Resolved |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for row in result["incompatible_details"]:
        lines.append(
            f"| {row['group_id']} | {row['color_relation']} | {row['persistent_answer']} | {row['transient_answer']} | {row['video_patch_answer']} | {row['text_patch_answer']} | {row['joint_patch_answer']} | {row['resolved']} |"
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "Per-relation outcomes are descriptive at two observations per directed relation. The all-confirmatory decision requires both preregistered gates and all five endpoints.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-predictions", type=Path, required=True)
    parser.add_argument("--persistent-predictions", type=Path, required=True)
    parser.add_argument("--probe-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_jsonl(args.transient_predictions),
        load_jsonl(args.persistent_predictions),
        load_json(args.probe_input),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
