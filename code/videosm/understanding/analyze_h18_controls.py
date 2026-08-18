#!/usr/bin/env python3
"""Apply pre-registered H1.8 head and donor specificity endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from analyze_paired_cma import bootstrap_mean_ci, group_score_maps


CANDIDATE = (19, 23)
BOTTOM = [(19, 0), (19, 12), (19, 27)]
RANDOM = [(19, 15), (19, 19), (19, 8)]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def marker_differences(
    transient_result: dict[str, Any],
    persistent_result: dict[str, Any],
) -> dict[str, dict[tuple[int, int], float]]:
    transient = group_score_maps(transient_result)
    persistent = group_score_maps(persistent_result)
    group_ids = sorted(set(transient) & set(persistent))
    if len(group_ids) != len(transient) or len(group_ids) != len(persistent):
        raise ValueError("Marker arms do not contain identical group IDs")
    return {
        group_id: {
            head: persistent[group_id][head] - transient[group_id][head]
            for head in set(transient[group_id]) & set(persistent[group_id])
        }
        for group_id in group_ids
    }


def head_specificity(
    differences: dict[str, dict[tuple[int, int], float]],
    controls: list[tuple[int, int]],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    group_ids = sorted(differences)
    candidate = np.array([differences[x][CANDIDATE] for x in group_ids], dtype=np.float64)
    control = np.array(
        [np.mean([differences[x][head] for head in controls]) for x in group_ids],
        dtype=np.float64,
    )
    contrast = bootstrap_mean_ci(candidate - control, seed=seed, resamples=resamples)
    return {
        "n": len(group_ids),
        "candidate_mean": float(candidate.mean()),
        "control_mean": float(control.mean()),
        "candidate_minus_control": contrast,
        "controls": [f"L{layer}H{head}" for layer, head in controls],
    }


def donor_values(control_result: dict[str, Any], mode: str, head: tuple[int, int] = CANDIDATE) -> dict[str, float]:
    layer, head_index = head
    return {
        str(row["group_id"]): float(row["effect"])
        for row in control_result["rows"]
        if row["mode"] == mode and int(row["layer"]) == layer and int(row["head"]) == head_index
    }


def donor_metric(values: dict[str, float], seed: int, resamples: int) -> dict[str, Any]:
    vector = np.array([values[x] for x in sorted(values)], dtype=np.float64)
    result = bootstrap_mean_ci(vector, seed=seed, resamples=resamples)
    return {
        "n": len(vector),
        "mean": result["mean"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "positive": int(np.sum(vector > 0)),
        "zero": int(np.sum(vector == 0)),
    }


def paired_donor_contrast(
    left: dict[str, float],
    right: dict[str, float],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    group_ids = sorted(set(left) & set(right))
    if len(group_ids) != len(left) or len(group_ids) != len(right):
        raise ValueError("Donor modes do not contain identical group IDs")
    difference = np.array([left[x] - right[x] for x in group_ids], dtype=np.float64)
    result = bootstrap_mean_ci(difference, seed=seed, resamples=resamples)
    return {"n": len(group_ids), **result, "positive": int(np.sum(difference > 0))}


def direction_audit(
    control_result: dict[str, Any],
    mode: str,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    candidate_rows = [
        row
        for row in control_result["rows"]
        if row["mode"] == mode and (int(row["layer"]), int(row["head"])) == CANDIDATE
    ]
    result = {}
    for offset, source in enumerate(["left", "right"]):
        values = {str(row["group_id"]): float(row["effect"]) for row in candidate_rows if row["source_label"] == source}
        result[source] = donor_metric(values, seed + offset, resamples)
    return result


def analyze(
    transient_result: dict[str, Any],
    persistent_result: dict[str, Any],
    donor_result: dict[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    if donor_result.get("failures"):
        raise ValueError(f"Donor control failures present: {donor_result['failures']}")
    if int(donor_result.get("num_completed_groups", 0)) != int(donor_result.get("num_groups", -1)):
        raise ValueError("Donor controls are incomplete")

    differences = marker_differences(transient_result, persistent_result)
    bottom = head_specificity(differences, BOTTOM, seed, resamples)
    random = head_specificity(differences, RANDOM, seed + 1, resamples)

    modes = {
        mode: donor_metric(donor_values(donor_result, mode), seed + 10 + index, resamples)
        for index, mode in enumerate(
            ["matched_forward", "matched_reverse", "shuffled_same_label", "shuffled_opposite_label"]
        )
    }
    same = donor_values(donor_result, "shuffled_same_label")
    opposite = donor_values(donor_result, "shuffled_opposite_label")
    semantic_contrast = paired_donor_contrast(same, opposite, seed + 20, resamples)

    endpoints = {
        "candidate_over_bottom": bool(
            bottom["candidate_minus_control"]["mean"] >= 0.10
            and bottom["candidate_minus_control"]["ci_low"] > 0
        ),
        "candidate_over_random": bool(
            random["candidate_minus_control"]["mean"] >= 0.05
            and random["candidate_minus_control"]["ci_low"] > 0
        ),
        "matched_reverse": bool(modes["matched_reverse"]["mean"] >= 0.10 and modes["matched_reverse"]["ci_low"] > 0),
        "shuffled_same_label": bool(
            modes["shuffled_same_label"]["mean"] >= 0.10
            and modes["shuffled_same_label"]["ci_low"] > 0
        ),
        "semantic_donor_specificity": bool(
            semantic_contrast["mean"] >= 0.10 and semantic_contrast["ci_low"] > 0
        ),
    }
    endpoints["all_controls"] = all(endpoints.values())
    return {
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "candidate": "L19H23",
        "bottom_specificity": bottom,
        "random_specificity": random,
        "donor_modes": modes,
        "same_minus_opposite": semantic_contrast,
        "direction_audit": {
            mode: direction_audit(donor_result, mode, seed + 100 + index * 10, resamples)
            for index, mode in enumerate(["matched_forward", "matched_reverse"])
        },
        "endpoints": endpoints,
    }


def render_markdown(result: dict[str, Any]) -> str:
    bottom = result["bottom_specificity"]
    random = result["random_specificity"]
    lines = [
        "# H1.8 Identity-Selection Gate Specificity Analysis",
        "",
        "## Pre-Registered Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired-bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Candidate over bottom | {result['endpoints']['candidate_over_bottom']} | {bottom['candidate_minus_control']['mean']:.6f} | [{bottom['candidate_minus_control']['ci_low']:.6f}, {bottom['candidate_minus_control']['ci_high']:.6f}] |",
        f"| Candidate over random | {result['endpoints']['candidate_over_random']} | {random['candidate_minus_control']['mean']:.6f} | [{random['candidate_minus_control']['ci_low']:.6f}, {random['candidate_minus_control']['ci_high']:.6f}] |",
    ]
    for mode in ["matched_reverse", "shuffled_same_label"]:
        item = result["donor_modes"][mode]
        lines.append(
            f"| {mode} | {result['endpoints'][mode]} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] |"
        )
    semantic = result["same_minus_opposite"]
    lines.append(
        f"| Same-label minus opposite-label donor | {result['endpoints']['semantic_donor_specificity']} | {semantic['mean']:.6f} | [{semantic['ci_low']:.6f}, {semantic['ci_high']:.6f}] |"
    )
    lines.append(f"| All controls | {result['endpoints']['all_controls']} | n/a | n/a |")
    lines.extend(
        [
            "",
            "## Head Specificity",
            "",
            f"- Candidate marker contrast: `{bottom['candidate_mean']:.6f}`.",
            f"- Bottom-control mean ({', '.join(bottom['controls'])}): `{bottom['control_mean']:.6f}`.",
            f"- Random-control mean ({', '.join(random['controls'])}): `{random['control_mean']:.6f}`.",
            "",
            "## Donor Modes at L19H23",
            "",
            "| Mode | Mean | 95% CI | Positive / zero groups |",
            "|---|---:|---:|---:|",
        ]
    )
    for mode, item in result["donor_modes"].items():
        lines.append(
            f"| {mode} | {item['mean']:.6f} | [{item['ci_low']:.6f}, {item['ci_high']:.6f}] | {item['positive']} / {item['zero']} |"
        )
    lines.extend(["", "## Direction Audit", ""])
    for mode, by_direction in result["direction_audit"].items():
        for direction, item in by_direction.items():
            lines.append(
                f"- `{mode}`, source `{direction}`: mean={item['mean']:.6f}, CI=[{item['ci_low']:.6f}, {item['ci_high']:.6f}]."
            )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "These controls establish logit-level head and donor specificity. They do not yet demonstrate generation-level behavioral repair.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-selection", type=Path, required=True)
    parser.add_argument("--persistent-selection", type=Path, required=True)
    parser.add_argument("--donor-controls", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        load_json(args.transient_selection),
        load_json(args.persistent_selection),
        load_json(args.donor_controls),
        args.seed,
        args.resamples,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
