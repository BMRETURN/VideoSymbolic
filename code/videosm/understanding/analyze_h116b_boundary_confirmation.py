#!/usr/bin/env python3
"""Confirm the selected Qwen3-VL-32B L48/L52 handoff boundary on a new seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h112_necessity import condition_summary
from analyze_h115_scale_behavior import load_jsonl, paired_model_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


LAYERS = [48, 52]


def _condition(layer: int, region: str) -> str:
    return f"l{layer}_{region}"


def analyze(
    transient_predictions: list[dict[str, Any]],
    persistent_predictions: list[dict[str, Any]],
    residual: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    behavior = paired_model_summary(transient_predictions, persistent_predictions)
    if not behavior["gates"]["all_behavior_gates"]:
        raise ValueError("New-seed behavior gate failed; residual confirmation is not interpretable")
    if residual.get("surface") != "decoder_layer_input_residual":
        raise ValueError("Unexpected intervention surface")
    if residual.get("failures"):
        raise ValueError(f"Boundary confirmation failures present: {residual['failures']}")
    if int(residual.get("num_groups", 0)) != 48 or int(residual.get("num_completed_groups", 0)) != 48:
        raise ValueError("Boundary confirmation must contain all 48 groups")
    if list(residual.get("layers", [])) != LAYERS or not residual.get("core_only"):
        raise ValueError("Residual run does not match the frozen L48/L52 design")
    if any(int(row.get("hook_patches", 0)) != 1 for row in residual["rows"]):
        raise ValueError("A residual hook did not patch exactly once")

    group_ids = sorted({str(row["group_id"]) for row in residual["rows"]})
    if group_ids != [f"binding_{index:04d}" for index in range(48)]:
        raise ValueError("Boundary confirmation requires binding_0000 through binding_0047")
    expected_conditions = {
        _condition(layer, region)
        for layer in LAYERS
        for region in ("video_all", "post_video_text", "full_sequence")
    }
    if {str(row["condition"]) for row in residual["rows"]} != expected_conditions:
        raise ValueError("Unexpected residual condition set")

    lookup = {
        (str(row["group_id"]), str(row["condition"])): row for row in residual["rows"]
    }
    vectors: dict[str, np.ndarray] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for condition in sorted(expected_conditions):
        rows = [lookup[(group_id, condition)] for group_id in group_ids]
        vectors[condition] = np.array(
            [int(row["baseline_correct"]) - int(row["patched_correct"]) for row in rows],
            dtype=np.float64,
        )
        summary = condition_summary(rows)
        summary["transient_reference_agreement"] = sum(
            bool(row["matches_transient_reference"]) for row in rows
        ) / len(rows)
        summaries[condition] = summary

    v48 = _condition(48, "video_all")
    t48 = _condition(48, "post_video_text")
    v52 = _condition(52, "video_all")
    t52 = _condition(52, "post_video_text")
    d48 = vectors[v48] - vectors[t48]
    d52 = vectors[v52] - vectors[t52]
    l48_dominance = bootstrap_mean_ci(d48, seed, resamples)
    l52_dominance = bootstrap_mean_ci(-d52, seed + 1, resamples)
    boundary_switch = bootstrap_mean_ci(d48 - d52, seed + 2, resamples)
    full_conditions = [_condition(layer, "full_sequence") for layer in LAYERS]
    reachability = all(
        summaries[condition]["transient_reference_agreement"] == 1.0
        and summaries[condition]["parsed_rate"] >= 0.95
        for condition in full_conditions
    )
    exact_transfer = bool(
        summaries[v48]["transient_reference_agreement"] >= 0.90
        and summaries[t52]["transient_reference_agreement"] >= 0.90
        and summaries[v48]["transient_reference_agreement"]
        > summaries[t48]["transient_reference_agreement"]
        and summaries[t52]["transient_reference_agreement"]
        > summaries[v52]["transient_reference_agreement"]
    )
    endpoints = {
        "l48_video_dominance": bool(
            l48_dominance["mean"] >= 0.30 and l48_dominance["ci_low"] > 0
        ),
        "l52_text_dominance": bool(
            l52_dominance["mean"] >= 0.30 and l52_dominance["ci_low"] > 0
        ),
        "boundary_switch": bool(
            boundary_switch["mean"] >= 0.60 and boundary_switch["ci_low"] > 0
        ),
        "full_sequence_reachability": bool(reachability),
        "exact_regional_transfer": exact_transfer,
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    baseline_rows = [lookup[(group_id, v48)] for group_id in group_ids]
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "behavior": behavior,
        "baseline": {
            "persistent_correct": sum(bool(row["baseline_correct"]) for row in baseline_rows),
            "transient_correct": sum(
                bool(row["transient_reference_correct"]) for row in baseline_rows
            ),
        },
        "condition_summaries": summaries,
        "contrasts": {
            "l48_video_minus_text": l48_dominance,
            "l52_text_minus_video": l52_dominance,
            "l48_to_l52_dominance_switch": boundary_switch,
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]["attribute_tracking"]
    baseline = result["baseline"]
    lines = [
        "# H1.16b New-Seed Qwen3-VL-32B Boundary Confirmation",
        "",
        "## Independent Behavior Gate",
        "",
        f"- Attribute: `{behavior['transient_correct']}/{behavior['n']} -> {behavior['persistent_correct']}/{behavior['n']}`; delta `{behavior['accuracy_delta']:.4f}`.",
        f"- Persistent-only={behavior['persistent_only']}, transient-only={behavior['transient_only']}, two-sided p=`{behavior['sign_test']['two_sided_p']:.6g}`.",
        f"- Parse rates: `{behavior['transient_parse_rate']:.3f}/{behavior['persistent_parse_rate']:.3f}`; all behavior gates: `{result['behavior']['gates']['all_behavior_gates']}`.",
        "",
        "## Residual Integrity",
        "",
        f"- Groups: `{result['num_groups']}`; persistent/transient baseline `{baseline['persistent_correct']}/48 -> {baseline['transient_correct']}/48`.",
        "- Six conditions completed with exactly one prefill hook patch per group.",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
    ]
    for key, label, contrast in [
        ("l48_video_dominance", "L48 video dominance", "l48_video_minus_text"),
        ("l52_text_dominance", "L52 text dominance", "l52_text_minus_video"),
        ("boundary_switch", "L48-to-L52 dominance switch", "l48_to_l52_dominance_switch"),
    ]:
        item = result["contrasts"][contrast]
        lines.append(
            f"| {label} | {result['endpoints'][key]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| Full-sequence reachability | {result['endpoints']['full_sequence_reachability']} | n/a | n/a |",
            f"| Exact regional transfer | {result['endpoints']['exact_regional_transfer']} | n/a | n/a |",
            f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            "## Region Outcomes",
            "",
            "| Layer/region | Harm | Damages | Repairs | Transient agreement | Parsed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for layer in LAYERS:
        for region in ("video_all", "post_video_text", "full_sequence"):
            condition = _condition(layer, region)
            item = result["condition_summaries"][condition]
            lines.append(
                f"| {condition} | {item['net_harm']:.4f} | {item['damages']} | {item['repairs']} | {item['transient_reference_agreement']:.3f} | {item['parsed_rate']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "The confirmation seed was generated after freezing L48/L52 and is not pooled with H1.16 discovery estimates.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-predictions", type=Path, required=True)
    parser.add_argument("--persistent-predictions", type=Path, required=True)
    parser.add_argument("--residual-input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_jsonl(args.transient_predictions),
        load_jsonl(args.persistent_predictions),
        load_json(args.residual_input),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
