#!/usr/bin/env python3
"""Video RSA probing (temporal / spatial / attribute targets)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def cosine_rsm(vectors: np.ndarray) -> np.ndarray:
    v = vectors.astype(np.float32)
    denom = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    vn = v / denom
    return vn @ vn.T


def upper_tri_flat(x: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(x.shape[0], k=1)
    return x[idx]


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.size != b.size or a.size == 0:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
    return float((a * b).sum() / denom)


def binary_target_rsm(labels: list[Any]) -> np.ndarray:
    n = len(labels)
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            out[i, j] = 1.0 if labels[i] == labels[j] else 0.0
    return out


def run_video_rsa(
    runner: Any,
    samples: list[dict[str, Any]],
    fps: float = 1.0,
    max_samples: int = 32,
) -> dict[str, Any]:
    rows = samples[:max_samples]

    mention_vectors_by_layer: dict[int, list[np.ndarray]] = defaultdict(list)
    last_vectors_by_layer: dict[int, list[np.ndarray]] = defaultdict(list)

    labels_temporal: list[Any] = []
    labels_spatial: list[Any] = []
    labels_attr: list[Any] = []

    valid_rows = 0
    for row in rows:
        try:
            _, hidden_states, input_ids = runner.forward_logits_and_hidden(
                video_path=row["video_path"],
                text_prompt=row["prompt"],
                fps=fps,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            if hidden_states is None:
                continue
            mention_phrase = str(row.get("mention_phrase", "EntityA"))
            mention_idx = runner.find_token_index_for_phrase(input_ids, mention_phrase)
            if mention_idx < 0:
                mention_idx = max(0, len(input_ids) // 2)
            last_idx = hidden_states[0].shape[0] - 1

            for l in range(1, len(hidden_states)):
                h = hidden_states[l]
                mention_vectors_by_layer[l - 1].append(h[mention_idx].copy())
                last_vectors_by_layer[l - 1].append(h[last_idx].copy())

            labels_temporal.append(row.get("target_temporal_id", 0))
            labels_spatial.append(row.get("target_spatial_position", 0))
            labels_attr.append(row.get("target_attribute", "unknown"))
            valid_rows += 1
        except Exception:
            continue

    if valid_rows < 4:
        return {
            "num_valid_samples": valid_rows,
            "error": "Not enough valid samples for RSA (need >=4).",
        }

    target_temporal = upper_tri_flat(binary_target_rsm(labels_temporal))
    target_spatial = upper_tri_flat(binary_target_rsm(labels_spatial))
    target_attr = upper_tri_flat(binary_target_rsm(labels_attr))

    def compute_corr(vectors_by_layer: dict[int, list[np.ndarray]]) -> dict[str, dict[int, float]]:
        out_temporal: dict[int, float] = {}
        out_spatial: dict[int, float] = {}
        out_attr: dict[int, float] = {}
        for layer_idx, vecs in vectors_by_layer.items():
            x = upper_tri_flat(cosine_rsm(np.stack(vecs, axis=0)))
            out_temporal[layer_idx] = pearson_corr(x, target_temporal)
            out_spatial[layer_idx] = pearson_corr(x, target_spatial)
            out_attr[layer_idx] = pearson_corr(x, target_attr)
        return {
            "temporal_id": out_temporal,
            "spatial_position": out_spatial,
            "entity_attribute": out_attr,
        }

    mention_res = compute_corr(mention_vectors_by_layer)
    last_res = compute_corr(last_vectors_by_layer)

    def best_layer(stat: dict[int, float]) -> dict[str, Any]:
        if not stat:
            return {"layer": None, "value": None}
        k = max(stat, key=lambda x: stat[x])
        return {"layer": int(k), "value": float(stat[k])}

    return {
        "num_valid_samples": valid_rows,
        "mention_token_rsa": mention_res,
        "last_token_rsa": last_res,
        "best_layers": {
            "mention_temporal": best_layer(mention_res["temporal_id"]),
            "mention_spatial": best_layer(mention_res["spatial_position"]),
            "mention_attribute": best_layer(mention_res["entity_attribute"]),
            "last_temporal": best_layer(last_res["temporal_id"]),
            "last_spatial": best_layer(last_res["spatial_position"]),
            "last_attribute": best_layer(last_res["entity_attribute"]),
        },
    }

