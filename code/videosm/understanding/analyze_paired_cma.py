#!/usr/bin/env python3
"""Analyze paired transient/persistent behavior and per-example CMA effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest, spearmanr


CONDITIONS = ["temporal_id_retrieval", "temporal_id_selection", "feature_retrieval"]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def bootstrap_mean_ci(values: np.ndarray, seed: int, resamples: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("bootstrap values must be a non-empty vector")
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    batch = 10_000
    for start in range(0, resamples, batch):
        end = min(start + batch, resamples)
        indices = rng.integers(0, len(values), size=(end - start, len(values)))
        means[start:end] = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high)}


def behavior_comparison(transient: list[dict[str, Any]], persistent: list[dict[str, Any]]) -> dict[str, Any]:
    left = {str(row["sample_id"]): row for row in transient}
    right = {str(row["sample_id"]): row for row in persistent}
    common = sorted(set(left) & set(right))
    if len(common) != len(left) or len(common) != len(right):
        raise ValueError("Behavior arms do not contain identical sample IDs")

    result: dict[str, Any] = {}
    for task in ["all", "spatial_tracking", "attribute_tracking"]:
        sample_ids = common if task == "all" else [x for x in common if left[x].get("task_type") == task]
        left_ok = np.array(
            [left[x]["parsed_answer"].lower() == left[x]["expected_answer"].lower() for x in sample_ids],
            dtype=bool,
        )
        right_ok = np.array(
            [right[x]["parsed_answer"].lower() == right[x]["expected_answer"].lower() for x in sample_ids],
            dtype=bool,
        )
        persistent_only = int(np.sum(~left_ok & right_ok))
        transient_only = int(np.sum(left_ok & ~right_ok))
        discordant = persistent_only + transient_only
        exact_p = (
            float(binomtest(min(persistent_only, transient_only), discordant, 0.5).pvalue)
            if discordant
            else 1.0
        )
        transient_accuracy = float(left_ok.mean()) if len(sample_ids) else 0.0
        persistent_accuracy = float(right_ok.mean()) if len(sample_ids) else 0.0
        result[task] = {
            "n": len(sample_ids),
            "transient_correct": int(left_ok.sum()),
            "persistent_correct": int(right_ok.sum()),
            "transient_accuracy": transient_accuracy,
            "persistent_accuracy": persistent_accuracy,
            "accuracy_delta": persistent_accuracy - transient_accuracy,
            "persistent_only": persistent_only,
            "transient_only": transient_only,
            "mcnemar_exact_two_sided_p": exact_p,
        }
    return result


def group_score_maps(result: dict[str, Any]) -> dict[str, dict[tuple[int, int], float]]:
    groups: dict[str, dict[tuple[int, int], float]] = {}
    for item in result.get("group_scores", []):
        scores = {
            (int(entry["layer"]), int(entry["head"])): float(entry["score"])
            for entry in item.get("scores", [])
        }
        groups[str(item["group_id"])] = scores
    if not groups:
        raise ValueError("CMA result has no per-example group_scores")
    return groups


def paired_metric(
    transient: dict[str, dict[tuple[int, int], float]],
    persistent: dict[str, dict[tuple[int, int], float]],
    selector: Callable[[dict[tuple[int, int], float]], float],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    group_ids = sorted(set(transient) & set(persistent))
    if len(group_ids) != len(transient) or len(group_ids) != len(persistent):
        raise ValueError("CMA arms do not contain identical group IDs")
    transient_values = np.array([selector(transient[x]) for x in group_ids], dtype=np.float64)
    persistent_values = np.array([selector(persistent[x]) for x in group_ids], dtype=np.float64)
    diff = persistent_values - transient_values
    interval = bootstrap_mean_ci(diff, seed=seed, resamples=resamples)
    return {
        "n": len(group_ids),
        "transient_mean": float(transient_values.mean()),
        "persistent_mean": float(persistent_values.mean()),
        "difference": interval,
        "num_positive_differences": int(np.sum(diff > 0)),
        "num_zero_differences": int(np.sum(diff == 0)),
    }


def direction_stratification(
    transient: dict[str, dict[tuple[int, int], float]],
    persistent: dict[str, dict[tuple[int, int], float]],
    manifest: list[dict[str, Any]],
    selector: Callable[[dict[tuple[int, int], float]], float],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    labels = {str(row["group_id"]): str(row["a1_selection"]).lower() for row in manifest}
    result: dict[str, Any] = {}
    for offset, label in enumerate(["left", "right"]):
        group_ids = sorted(x for x in transient if labels.get(x) == label)
        if not group_ids:
            result[label] = {"n": 0}
            continue
        result[label] = paired_metric(
            {x: transient[x] for x in group_ids},
            {x: persistent[x] for x in group_ids},
            selector,
            seed + offset,
            resamples,
        )
    return result


def head_rank(result: dict[str, Any], layer: int, head: int) -> int | None:
    for index, item in enumerate(result.get("top_heads", []), start=1):
        if int(item["layer"]) == layer and int(item["head"]) == head:
            return index
    return None


def ranking_stability(discovery: dict[str, Any], confirmation: dict[str, Any], top_k: int = 8) -> dict[str, Any]:
    def score_map(obj: dict[str, Any]) -> dict[tuple[int, int], float]:
        return {
            (int(x["layer"]), int(x["head"])): float(x["score"])
            for x in obj.get("top_heads", [])
        }

    left = score_map(discovery)
    right = score_map(confirmation)
    common = sorted(set(left) & set(right))
    rho = float(spearmanr([left[x] for x in common], [right[x] for x in common]).statistic)
    top_left = set(sorted(left, key=left.get, reverse=True)[:top_k])
    top_right = set(sorted(right, key=right.get, reverse=True)[:top_k])
    union = top_left | top_right
    return {
        "num_common_heads": len(common),
        "spearman_rho": rho,
        "top_k": top_k,
        "top_overlap": len(top_left & top_right),
        "top_jaccard": float(len(top_left & top_right) / len(union)) if union else 0.0,
    }


def analyze(
    transient_root: Path,
    persistent_root: Path,
    model_key: str,
    seed: int,
    resamples: int,
    discovery_persistent_root: Path | None = None,
) -> dict[str, Any]:
    transient_model = transient_root / model_key
    persistent_model = persistent_root / model_key
    behavior = behavior_comparison(
        load_jsonl(transient_model / "controlled_predictions.jsonl"),
        load_jsonl(persistent_model / "controlled_predictions.jsonl"),
    )

    cma: dict[str, Any] = {}
    raw_results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for offset, condition in enumerate(CONDITIONS):
        transient_result = load_json(transient_model / f"cma_video_{condition}.json")
        persistent_result = load_json(persistent_model / f"cma_video_{condition}.json")
        transient_groups = group_score_maps(transient_result)
        persistent_groups = group_score_maps(persistent_result)
        raw_results[condition] = (transient_result, persistent_result)
        condition_result = {
            "grid_mean": paired_metric(
                transient_groups,
                persistent_groups,
                lambda scores: float(np.mean(list(scores.values()))),
                seed + offset,
                resamples,
            )
        }
        for layer in [19, 27]:
            condition_result[f"layer_{layer}_mean"] = paired_metric(
                transient_groups,
                persistent_groups,
                lambda scores, selected_layer=layer: float(
                    np.mean([value for (current_layer, _), value in scores.items() if current_layer == selected_layer])
                ),
                seed + 10 + offset + layer,
                resamples,
            )
        cma[condition] = condition_result

    selection_transient, selection_persistent = raw_results["temporal_id_selection"]
    selection_transient_groups = group_score_maps(selection_transient)
    selection_persistent_groups = group_score_maps(selection_persistent)
    selected_head = paired_metric(
        selection_transient_groups,
        selection_persistent_groups,
        lambda scores: scores[(19, 23)],
        seed + 100,
        resamples,
    )
    selected_head["persistent_rank"] = head_rank(selection_persistent, 19, 23)
    cma["temporal_id_selection"]["head_L19H23"] = selected_head
    cma_manifest = load_jsonl(transient_root / "data_controlled" / "controlled_cma_manifest.jsonl")
    cma["temporal_id_selection"]["head_L19H23_direction_audit"] = direction_stratification(
        selection_transient_groups,
        selection_persistent_groups,
        cma_manifest,
        lambda scores: scores[(19, 23)],
        seed + 200,
        resamples,
    )

    behavior_attribute = behavior["attribute_tracking"]
    behavior_spatial = behavior["spatial_tracking"]
    head_diff = selected_head["difference"]
    layer_diff = cma["temporal_id_selection"]["layer_19_mean"]["difference"]
    endpoints = {
        "behavior": bool(
            behavior_attribute["accuracy_delta"] >= 0.20
            and behavior_attribute["mcnemar_exact_two_sided_p"] < 0.05
            and abs(behavior_spatial["accuracy_delta"]) <= 0.05
        ),
        "primary_head": bool(
            head_diff["mean"] >= 0.03
            and head_diff["ci_low"] > 0
            and selected_head["persistent_rank"] is not None
            and selected_head["persistent_rank"] <= 10
        ),
        "layer_19": bool(layer_diff["mean"] >= 0.005 and layer_diff["ci_low"] > 0),
    }
    endpoints["all_confirmatory"] = all(endpoints.values())

    result: dict[str, Any] = {
        "transient_root": str(transient_root.resolve()),
        "persistent_root": str(persistent_root.resolve()),
        "model": model_key,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "behavior": behavior,
        "cma": cma,
        "endpoints": endpoints,
    }
    if discovery_persistent_root is not None:
        discovery_model = discovery_persistent_root / model_key
        result["discovery_confirmation_stability"] = {
            condition: ranking_stability(
                load_json(discovery_model / f"cma_video_{condition}.json"),
                raw_results[condition][1],
            )
            for condition in CONDITIONS
        }
    return result


def render_markdown(result: dict[str, Any]) -> str:
    behavior = result["behavior"]
    selection = result["cma"]["temporal_id_selection"]
    feature = result["cma"]["feature_retrieval"]
    head = selection["head_L19H23"]
    layer = selection["layer_19_mean"]
    lines = [
        "# H1.7 Held-Out Paired CMA Analysis",
        "",
        "## Pre-Registered Endpoints",
        "",
        "| Endpoint | Passed | Estimate | 95% paired bootstrap CI |",
        "|---|---:|---:|---:|",
        f"| Behavior | {result['endpoints']['behavior']} | attribute delta={behavior['attribute_tracking']['accuracy_delta']:.4f}, p={behavior['attribute_tracking']['mcnemar_exact_two_sided_p']:.6g}; spatial delta={behavior['spatial_tracking']['accuracy_delta']:.4f} | n/a |",
        f"| L19H23 selection | {result['endpoints']['primary_head']} | delta={head['difference']['mean']:.6f}, persistent rank={head['persistent_rank']} | [{head['difference']['ci_low']:.6f}, {head['difference']['ci_high']:.6f}] |",
        f"| L19 selection layer | {result['endpoints']['layer_19']} | delta={layer['difference']['mean']:.6f} | [{layer['difference']['ci_low']:.6f}, {layer['difference']['ci_high']:.6f}] |",
        f"| All confirmatory | {result['endpoints']['all_confirmatory']} | n/a | n/a |",
        "",
        "## Behavior",
        "",
        "| Task | Transient | Persistent | Delta | Persistent-only / transient-only | Exact p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in ["all", "spatial_tracking", "attribute_tracking"]:
        item = behavior[task]
        lines.append(
            f"| {task} | {item['transient_correct']}/{item['n']} | {item['persistent_correct']}/{item['n']} | "
            f"{item['accuracy_delta']:.4f} | {item['persistent_only']} / {item['transient_only']} | "
            f"{item['mcnemar_exact_two_sided_p']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## CMA Summary",
            "",
            "| Metric | Transient | Persistent | Difference | 95% CI |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    metrics = [
        ("Selection grid", selection["grid_mean"]),
        ("Selection L19", layer),
        ("Selection L19H23", head),
        ("Feature grid", feature["grid_mean"]),
        ("Feature L27", feature["layer_27_mean"]),
    ]
    for name, item in metrics:
        diff = item["difference"]
        lines.append(
            f"| {name} | {item['transient_mean']:.6f} | {item['persistent_mean']:.6f} | "
            f"{diff['mean']:.6f} | [{diff['ci_low']:.6f}, {diff['ci_high']:.6f}] |"
        )
    lines.extend(["", "## Direction Audit for L19H23", ""])
    lines.append("| Original selection answer | Difference | 95% CI | Positive / zero groups |")
    lines.append("|---|---:|---:|---:|")
    for label, item in selection["head_L19H23_direction_audit"].items():
        if not item["n"]:
            continue
        diff = item["difference"]
        lines.append(
            f"| {label} | {diff['mean']:.6f} | [{diff['ci_low']:.6f}, {diff['ci_high']:.6f}] | "
            f"{item['num_positive_differences']} / {item['num_zero_differences']} |"
        )
    if "discovery_confirmation_stability" in result:
        lines.extend(["", "## Discovery-to-Confirmation Ranking Stability", ""])
        for condition, item in result["discovery_confirmation_stability"].items():
            lines.append(
                f"- `{condition}`: rho={item['spearman_rho']:.4f}, top-{item['top_k']} overlap="
                f"{item['top_overlap']}, Jaccard={item['top_jaccard']:.4f}."
            )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "This report applies the pre-registered H1.7 thresholds. Random-head, bottom-head, shuffled-donor, and reverse-patching controls are still required before a circuit claim.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transient-root", type=Path, required=True)
    parser.add_argument("--persistent-root", type=Path, required=True)
    parser.add_argument("--model-key", default="qwen2_5_vl")
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--discovery-persistent-root", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(
        args.transient_root,
        args.persistent_root,
        args.model_key,
        args.seed,
        args.resamples,
        args.discovery_persistent_root,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_markdown.write_text(render_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
