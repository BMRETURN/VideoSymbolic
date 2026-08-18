#!/usr/bin/env python3
"""Analyze H1.13 head-set and layer-level reverse necessity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_h112_necessity import condition_summary
from analyze_h19_generation_rescue import load_json
from analyze_paired_cma import bootstrap_mean_ci


PAIR = "l19_pair"
SCANNED = "l19_scanned8"
RANDOM = "l19_random8"
FULL = "l19_full32"
NEIGHBORS = ["l18_full32", "l20_full32"]


def analyze(result: dict[str, Any], seed: int, resamples: int) -> dict[str, Any]:
    if result.get("condition_profile") != "h113":
        raise ValueError("Expected h113 condition profile")
    if result.get("failures"):
        raise ValueError(f"Distributed necessity failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Distributed necessity run is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A distributed necessity hook did not patch exactly once")

    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    conditions = sorted({str(row["condition"]) for row in result["rows"]})
    lookup = {(str(row["group_id"]), str(row["condition"])): row for row in result["rows"]}
    vectors = {}
    summaries = {}
    for condition in conditions:
        rows = [lookup[(group_id, condition)] for group_id in group_ids]
        vectors[condition] = np.array(
            [int(row["baseline_correct"]) - int(row["patched_correct"]) for row in rows],
            dtype=np.float64,
        )
        summaries[condition] = condition_summary(rows)

    full_over_pair = bootstrap_mean_ci(vectors[FULL] - vectors[PAIR], seed, resamples)
    neighbor_mean = np.mean(np.stack([vectors[name] for name in NEIGHBORS]), axis=0)
    layer_specificity = bootstrap_mean_ci(vectors[FULL] - neighbor_mean, seed + 1, resamples)
    set_specificity = bootstrap_mean_ci(vectors[SCANNED] - vectors[RANDOM], seed + 2, resamples)
    full = summaries[FULL]
    endpoints = {
        "full_l19_necessity": bool(
            full["damages"] >= 8
            and full["repairs"] <= 1
            and full["net_harm"] >= 0.15
            and full["sign_test"]["one_sided_p"] < 0.01
        ),
        "distributed_over_pair": bool(full_over_pair["ci_low"] > 0),
        "layer_specificity": bool(layer_specificity["ci_low"] > 0),
        "discovery_set_specificity": bool(set_specificity["ci_low"] > 0),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())
    final_token_locus = bool(full["net_harm"] >= 0.10 and full["sign_test"]["one_sided_p"] < 0.05)
    return {
        "num_groups": len(group_ids),
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "condition_summaries": summaries,
        "contrasts": {
            "full_l19_minus_pair": full_over_pair,
            "full_l19_minus_neighbor_mean": layer_specificity,
            "scanned8_minus_random8": set_specificity,
        },
        "interpretation_guardrails": {
            "final_prompt_l19_natural_locus_supported": final_token_locus,
            "reject_final_prompt_l19_locus": not final_token_locus,
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    summaries = result["condition_summaries"]
    contrasts = result["contrasts"]
    full = summaries[FULL]
    lines = [
        "# H1.13 Distributed Layer-Level Necessity",
        "",
        "## Confirmatory Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Full L19 necessity | {result['endpoints']['full_l19_necessity']} | damages={full['damages']}, repairs={full['repairs']}, net={full['net_harm']:.4f}, one-sided p={full['sign_test']['one_sided_p']:.6g} | n/a |",
    ]
    for key, label, contrast in [
        ("distributed_over_pair", "Full L19 over pair", "full_l19_minus_pair"),
        ("layer_specificity", "L19 over neighbor mean", "full_l19_minus_neighbor_mean"),
        ("discovery_set_specificity", "Scanned8 over random8", "scanned8_minus_random8"),
    ]:
        item = contrasts[contrast]
        lines.append(
            f"| {label} | {result['endpoints'][key]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    lines.extend(
        [
            f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
            "",
            "## Generation Outcomes",
            "",
            "| Condition | Accuracy | Damages | Repairs | Net harm | Parsed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in [PAIR, SCANNED, RANDOM, FULL, *NEIGHBORS]:
        item = summaries[condition]
        lines.append(
            f"| {condition} | {item['patched_correct']}/{item['n']} | {item['damages']} | {item['repairs']} | {item['net_harm']:.4f} | {item['parsed_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Locus Guardrail",
            "",
            f"- Final-prompt L19 natural locus supported: `{result['interpretation_guardrails']['final_prompt_l19_natural_locus_supported']}`.",
            f"- Reject final-prompt L19 locus: `{result['interpretation_guardrails']['reject_final_prompt_l19_locus']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.input), args.seed, args.resamples)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
