#!/usr/bin/env python3
"""Video PCA probing for mechanism and relative-vs-absolute analyses."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


MISSING_DEPS_HINT = (
    "Missing PCA deps. Install in vsm with: "
    "conda run -n vsm pip install matplotlib scikit-learn pandas scipy seaborn"
)


def ensure_pca_dependencies() -> None:
    try:
        import matplotlib  # noqa: F401
        import pandas  # noqa: F401
        import seaborn  # noqa: F401
        from sklearn.decomposition import PCA  # noqa: F401
        from sklearn.metrics import silhouette_score  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"{MISSING_DEPS_HINT}. Original error: {type(exc).__name__}: {exc}") from exc


def _safe_pca_2d(vectors: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA

    n, d = vectors.shape
    if n <= 1:
        return np.zeros((n, 2), dtype=np.float32)

    n_comp = int(min(2, n, d))
    pca = PCA(n_components=n_comp, random_state=0)
    out = pca.fit_transform(vectors)
    if n_comp == 1:
        out = np.concatenate([out, np.zeros((n, 1), dtype=out.dtype)], axis=1)
    return out.astype(np.float32)


def _safe_silhouette(vectors_2d: np.ndarray, labels: list[Any]) -> float:
    from sklearn.metrics import silhouette_score

    if vectors_2d.shape[0] < 4:
        return float("nan")
    arr = np.array(labels)
    uniq, cnt = np.unique(arr, return_counts=True)
    if len(uniq) < 2:
        return float("nan")
    if np.any(cnt < 2):
        return float("nan")
    try:
        return float(silhouette_score(vectors_2d, arr))
    except Exception:
        return float("nan")


def _collect_last_token_embeddings(
    runner: Any,
    samples: list[dict[str, Any]],
    fps: float,
    max_samples: int | None,
) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    rows = samples if (max_samples is None or max_samples < 0) else samples[: max(0, int(max_samples))]
    per_layer: dict[int, list[np.ndarray]] = defaultdict(list)
    valid_rows: list[dict[str, Any]] = []

    for row in rows:
        try:
            _, hidden_states, _ = runner.forward_logits_and_hidden(
                video_path=row["video_path"],
                text_prompt=row["prompt"],
                fps=fps,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            if not hidden_states:
                continue

            last_idx = hidden_states[0].shape[0] - 1
            for l in range(1, len(hidden_states)):
                h = hidden_states[l]
                per_layer[l - 1].append(h[last_idx].copy())
            valid_rows.append(row)
        except Exception:
            continue

    stacked: dict[int, np.ndarray] = {}
    for l, vecs in per_layer.items():
        if vecs:
            stacked[l] = np.stack(vecs, axis=0).astype(np.float32)
    return stacked, valid_rows


def _scan_layer_scores(
    layer_vectors: dict[int, np.ndarray],
    label_map: dict[str, list[Any]],
    scope_name: str,
) -> tuple[dict[str, dict[int, float]], dict[int, np.ndarray], list[dict[str, Any]]]:
    score_map: dict[str, dict[int, float]] = {k: {} for k in label_map}
    projections: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for layer in sorted(layer_vectors.keys()):
        vec = layer_vectors[layer]
        proj = _safe_pca_2d(vec)
        projections[layer] = proj
        for metric, labels in label_map.items():
            score = _safe_silhouette(proj, labels)
            score_map[metric][layer] = score
            rows.append(
                {
                    "dataset_scope": scope_name,
                    "metric": metric,
                    "layer": int(layer),
                    "score": None if math.isnan(score) else float(score),
                    "num_samples": int(vec.shape[0]),
                }
            )
    return score_map, projections, rows


def _best_layer(scores: dict[int, float]) -> tuple[int | None, float | None]:
    valid = {k: v for k, v in scores.items() if v is not None and np.isfinite(v)}
    if not valid:
        return None, None
    k = max(valid, key=lambda x: valid[x])
    return int(k), float(valid[k])


def _plot_layer_curves(score_map: dict[str, dict[int, float]], out_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 1, figsize=(9, 4), dpi=160)

    for metric, per_layer in score_map.items():
        xs = sorted(per_layer.keys())
        ys = [per_layer[x] for x in xs]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=metric)

    ax.set_title(title)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Silhouette Score (PCA-2D)")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_scatter(
    proj: np.ndarray,
    labels: list[Any],
    title: str,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.8), dpi=170)

    labels_str = [str(x) for x in labels]
    uniq = sorted(set(labels_str))
    palette = sns.color_palette("tab10", n_colors=max(2, len(uniq)))
    color_map = {u: palette[i % len(palette)] for i, u in enumerate(uniq)}

    for u in uniq:
        idx = [i for i, x in enumerate(labels_str) if x == u]
        arr = proj[idx]
        ax.scatter(arr[:, 0], arr[:, 1], s=16, alpha=0.85, c=[color_map[u]], label=u)

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    if len(uniq) <= 12:
        ax.legend(fontsize=8, loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_scatter_panel(
    projections: dict[int, np.ndarray],
    label_map: dict[str, list[Any]],
    rep_layers: dict[str, int | None],
    title: str,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    metrics = list(label_map.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.0 * len(metrics), 4.6), dpi=170)
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        layer = rep_layers.get(metric)
        if layer is None or layer not in projections:
            ax.text(0.5, 0.5, f"{metric}: no valid layer", ha="center", va="center", fontsize=12)
            ax.axis("off")
            continue

        proj = projections[layer]
        labels = [str(x) for x in label_map[metric]]
        uniq = sorted(set(labels))
        palette = sns.color_palette("tab10", n_colors=max(2, len(uniq)))
        c_map = {u: palette[i % len(palette)] for i, u in enumerate(uniq)}

        for u in uniq:
            idx = [i for i, x in enumerate(labels) if x == u]
            arr = proj[idx]
            ax.scatter(arr[:, 0], arr[:, 1], s=14, alpha=0.86, c=[c_map[u]], label=u)

        ax.set_title(f"{metric} @ layer {layer}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        if len(uniq) <= 10:
            ax.legend(fontsize=7, loc="best", frameon=True)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _analyze_scope(
    scope_name: str,
    layer_vectors: dict[int, np.ndarray],
    label_map: dict[str, list[Any]],
    out_dir: Path,
    figure_prefix: str,
    title_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ensure_pca_dependencies()

    score_map, projections, rows = _scan_layer_scores(layer_vectors=layer_vectors, label_map=label_map, scope_name=scope_name)

    rep_layers: dict[str, int | None] = {}
    rep_scores: dict[str, float | None] = {}
    for metric, stat in score_map.items():
        layer, score = _best_layer(stat)
        rep_layers[metric] = layer
        rep_scores[metric] = score

    figs: dict[str, str] = {}

    curve_path = out_dir / f"{figure_prefix}_layer_scores.png"
    _plot_layer_curves(score_map, curve_path, f"{title_prefix}: Layer-wise Separation")
    figs["layer_scores"] = str(curve_path)

    panel_path = out_dir / f"{figure_prefix}_scatter_panel.png"
    _plot_scatter_panel(
        projections=projections,
        label_map=label_map,
        rep_layers=rep_layers,
        title=f"{title_prefix}: PCA Scatter at Representative Layers",
        out_path=panel_path,
    )
    figs["scatter_panel"] = str(panel_path)

    for metric, layer in rep_layers.items():
        if layer is None or layer not in projections:
            continue
        single_path = out_dir / f"{figure_prefix}_scatter_{metric}.png"
        _plot_scatter(
            projections[layer],
            label_map[metric],
            title=f"{title_prefix}: {metric} @ layer {layer}",
            out_path=single_path,
        )
        figs[f"scatter_{metric}"] = str(single_path)

    serial_scores = {
        metric: {str(k): (None if math.isnan(v) else float(v)) for k, v in per_layer.items()}
        for metric, per_layer in score_map.items()
    }

    result = {
        "num_valid_samples": int(next(iter(layer_vectors.values())).shape[0]) if layer_vectors else 0,
        "representative_layers": rep_layers,
        "representative_scores": rep_scores,
        "layer_scores": serial_scores,
        "figures": figs,
    }
    return result, rows


def _subset_layers(layer_vectors: dict[int, np.ndarray], keep_indices: list[int]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    idx = np.array(keep_indices, dtype=np.int64)
    for l, v in layer_vectors.items():
        if v.shape[0] == 0 or len(keep_indices) == 0:
            out[l] = np.zeros((0, v.shape[1]), dtype=v.dtype)
        else:
            out[l] = v[idx]
    return out


def run_video_pca(
    runner: Any,
    mechanism_samples: list[dict[str, Any]],
    relative_absolute_samples: list[dict[str, Any]],
    output_dir: Path,
    fps: float = 1.0,
    max_mechanism_samples: int | None = 256,
    max_relative_samples: int | None = 512,
    run_relative_absolute: bool = True,
) -> dict[str, Any]:
    ensure_pca_dependencies()

    output_dir.mkdir(parents=True, exist_ok=True)

    mech_layers, mech_rows = _collect_last_token_embeddings(
        runner=runner,
        samples=mechanism_samples,
        fps=fps,
        max_samples=max_mechanism_samples,
    )

    rel_layers: dict[int, np.ndarray] = {}
    rel_rows: list[dict[str, Any]] = []
    if run_relative_absolute:
        rel_layers, rel_rows = _collect_last_token_embeddings(
            runner=runner,
            samples=relative_absolute_samples,
            fps=fps,
            max_samples=max_relative_samples,
        )

    if len(mech_rows) < 4:
        return {
            "status": "error",
            "error": "Not enough valid mechanism samples for PCA (need >=4).",
            "mechanism_valid": len(mech_rows),
        }

    mechanism_labels = {
        "temporal": [x.get("target_temporal_id", 0) for x in mech_rows],
        "spatial": [x.get("target_spatial_position", 0) for x in mech_rows],
        "feature": [x.get("target_attribute", "unknown") for x in mech_rows],
    }

    mechanism_res, score_rows = _analyze_scope(
        scope_name="mechanism",
        layer_vectors=mech_layers,
        label_map=mechanism_labels,
        out_dir=output_dir,
        figure_prefix="figure1b",
        title_prefix="Figure1b-style Mechanism PCA",
    )

    rel_payload: dict[str, Any]
    if not run_relative_absolute:
        rel_payload = {
            "status": "skipped",
            "reason": "pipeline.run_pca_relative_absolute=false",
            "all_objects": {"status": "skipped"},
            "central_object": {"status": "skipped"},
        }
        all_score_rows: list[dict[str, Any]] = score_rows
    elif len(rel_rows) < 4:
        rel_payload = {
            "status": "partial",
            "all_objects": {
                "num_valid_samples": len(rel_rows),
                "error": "Not enough valid relative/absolute samples (need >=4).",
            },
            "central_object": {
                "num_valid_samples": 0,
                "error": "Not enough central-object samples (need >=4).",
            },
        }
        all_score_rows = score_rows
    else:
        rel_all_labels = {
            "relative": [x.get("relative_position", "na") for x in rel_rows],
            "absolute": [x.get("absolute_position", -1) for x in rel_rows],
            "feature": [x.get("feature_label", "na") for x in rel_rows],
        }
        rel_all_res, rows_all = _analyze_scope(
            scope_name="relative_absolute_all",
            layer_vectors=rel_layers,
            label_map=rel_all_labels,
            out_dir=output_dir,
            figure_prefix="figure26_all",
            title_prefix="Figure26-style PCA (All Objects)",
        )

        central_idx = [i for i, r in enumerate(rel_rows) if bool(r.get("is_central_object", False))]
        if len(central_idx) >= 4:
            central_layers = _subset_layers(rel_layers, central_idx)
            central_rows = [rel_rows[i] for i in central_idx]
            central_labels = {
                "relative": [x.get("relative_position", "na") for x in central_rows],
                "absolute": [x.get("absolute_position", -1) for x in central_rows],
                "feature": [x.get("feature_label", "na") for x in central_rows],
            }
            rel_central_res, rows_central = _analyze_scope(
                scope_name="relative_absolute_central",
                layer_vectors=central_layers,
                label_map=central_labels,
                out_dir=output_dir,
                figure_prefix="figure26_central",
                title_prefix="Figure26-style PCA (Central Object)",
            )
            rel_payload = {
                "status": "ok",
                "all_objects": rel_all_res,
                "central_object": rel_central_res,
            }
            all_score_rows = score_rows + rows_all + rows_central
        else:
            rel_payload = {
                "status": "partial",
                "all_objects": rel_all_res,
                "central_object": {
                    "num_valid_samples": len(central_idx),
                    "error": "Not enough central-object samples (need >=4).",
                },
            }
            all_score_rows = score_rows + rows_all

    try:
        import pandas as pd

        df = pd.DataFrame(all_score_rows)
        csv_path = output_dir / "pca_layer_scores.csv"
        df.to_csv(csv_path, index=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to write pca_layer_scores.csv: {type(exc).__name__}: {exc}") from exc

    results = {
        "status": "ok",
        "token_strategy": "last_token",
        "num_layers_scanned": int(runner.num_layers),
        "mechanism": mechanism_res,
        "relative_absolute": rel_payload,
        "layer_scores_csv": str(output_dir / "pca_layer_scores.csv"),
    }
    return results
