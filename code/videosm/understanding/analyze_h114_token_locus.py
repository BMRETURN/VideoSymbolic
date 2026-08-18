#!/usr/bin/env python3
"""Analyze the H1.14a residual-stream token-locus screen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_h112_necessity import condition_summary
from analyze_h19_generation_rescue import load_json


REGION_ORDER = {
    "video_all": 0,
    "post_video_text": 1,
    "full_sequence": 2,
    "video_late_three_quarters": 3,
    "video_early_quarter": 4,
}


def condition_region(condition: str) -> str:
    for region in [
        "video_late_three_quarters",
        "video_early_quarter",
        "post_video_text",
        "full_sequence",
        "video_all",
        "final_token",
    ]:
        if condition.endswith(region):
            return region
    raise ValueError(f"Unknown condition region: {condition}")


def condition_layer(condition: str) -> int:
    return int(condition.split("_", 1)[0][1:])


def analyze(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("surface") != "decoder_layer_input_residual":
        raise ValueError("Unexpected intervention surface")
    if result.get("failures"):
        raise ValueError(f"Token-locus failures present: {result['failures']}")
    if int(result.get("num_completed_groups", 0)) != int(result.get("num_groups", -1)):
        raise ValueError("Token-locus screen is incomplete")
    if any(int(row.get("hook_patches", 0)) != 1 for row in result["rows"]):
        raise ValueError("A residual hook did not patch exactly once")

    group_ids = sorted({str(row["group_id"]) for row in result["rows"]})
    expected_ids = [f"binding_{index:04d}" for index in range(24)]
    if group_ids != expected_ids:
        raise ValueError("H1.14a must contain only binding_0000 through binding_0023")
    conditions = sorted({str(row["condition"]) for row in result["rows"]})
    summaries = {}
    for condition in conditions:
        rows = sorted(
            [row for row in result["rows"] if row["condition"] == condition],
            key=lambda row: str(row["group_id"]),
        )
        summary = condition_summary(rows)
        summary["transient_reference_agreement"] = sum(
            bool(row["matches_transient_reference"]) for row in rows
        ) / len(rows)
        summary["num_positions"] = sorted({int(row["num_positions"]) for row in rows})
        summaries[condition] = summary

    full_conditions = [condition for condition in conditions if condition.endswith("full_sequence")]
    positive_control_valid = all(
        summaries[condition]["transient_reference_agreement"] == 1.0
        and summaries[condition]["parsed_rate"] >= 0.95
        for condition in full_conditions
    )
    final_harm = summaries["l19_final_token"]["net_harm"]
    candidates = []
    for condition, summary in summaries.items():
        region = condition_region(condition)
        if region == "final_token":
            continue
        answer_classes = len(summary["patched_answer_counts"])
        passed = bool(
            summary["damages"] >= 4
            and summary["repairs"] <= 1
            and summary["parsed_rate"] >= 0.95
            and answer_classes >= 3
            and summary["net_harm"] > final_harm
        )
        if passed:
            candidates.append(
                {
                    "condition": condition,
                    "layer": condition_layer(condition),
                    "region": region,
                    "net_harm": summary["net_harm"],
                    "damages": summary["damages"],
                    "repairs": summary["repairs"],
                }
            )
    candidates.sort(
        key=lambda row: (
            -row["net_harm"],
            row["repairs"],
            row["layer"],
            REGION_ORDER[row["region"]],
        )
    )
    selected = candidates[0] if candidates else None
    baseline_rows = [row for row in result["rows"] if row["condition"] == conditions[0]]
    baseline = {
        "n": len(baseline_rows),
        "persistent_correct": sum(bool(row["baseline_correct"]) for row in baseline_rows),
        "transient_correct": sum(bool(row["transient_reference_correct"]) for row in baseline_rows),
        "persistent_only": sum(
            row["baseline_correct"] and (not row["transient_reference_correct"])
            for row in baseline_rows
        ),
        "transient_only": sum(
            (not row["baseline_correct"]) and row["transient_reference_correct"]
            for row in baseline_rows
        ),
    }
    return {
        "num_groups": len(group_ids),
        "baseline": baseline,
        "positive_control_valid": positive_control_valid,
        "condition_summaries": summaries,
        "candidate_conditions": candidates,
        "selected_candidate": selected,
        "heldout_group_ids": [f"binding_{index:04d}" for index in range(24, 48)],
    }


def render_markdown(result: dict[str, Any]) -> str:
    baseline = result["baseline"]
    lines = [
        "# H1.14a Residual-Stream Token-Locus Screen",
        "",
        "## Screen Integrity",
        "",
        f"- Groups: `{result['num_groups']}` (`binding_0000` through `binding_0023`).",
        f"- Persistent/transient attribute: `{baseline['persistent_correct']}/{baseline['n']} -> {baseline['transient_correct']}/{baseline['n']}`.",
        f"- Persistent-only={baseline['persistent_only']}, transient-only={baseline['transient_only']}.",
        f"- Full-sequence positive control valid: `{result['positive_control_valid']}`.",
        "",
        "## Token-Locus Outcomes",
        "",
        "| Condition | Positions | Accuracy | Damages | Repairs | Net harm | Transient agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, item in sorted(result["condition_summaries"].items()):
        positions = ",".join(str(value) for value in item["num_positions"])
        lines.append(
            f"| {condition} | {positions} | {item['patched_correct']}/{item['n']} | {item['damages']} | {item['repairs']} | {item['net_harm']:.4f} | {item['transient_reference_agreement']:.3f} |"
        )
    lines.extend(["", "## Candidate Selection", ""])
    if result["selected_candidate"] is None:
        lines.append("- No condition passed the pre-registered localization criteria.")
    else:
        selected = result["selected_candidate"]
        lines.append(
            f"- Selected: `{selected['condition']}` with damages={selected['damages']}, repairs={selected['repairs']}, net harm={selected['net_harm']:.4f}."
        )
    lines.extend(
        [
            f"- Number of passing candidates: `{len(result['candidate_conditions'])}`.",
            "- Held-out reserve remains `binding_0024` through `binding_0047`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(load_json(args.input))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
