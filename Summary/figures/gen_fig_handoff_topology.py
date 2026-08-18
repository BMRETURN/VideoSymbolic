#!/usr/bin/env python3
"""Generate the main confirmed handoff-topology figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Summary" / "experiments" / "H5_real_video"
OUTPUT = ROOT / "Summary" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "grid.linestyle": "-",
        "lines.linewidth": 1.6,
        "lines.markersize": 5.2,
    }
)


MODELS = [
    {
        "label": "Qwen3-VL-2B",
        "short": "Q3-2B",
        "color": "#009E73",
        "layers": (9, 12, 15),
        "total": 28,
        "result": "h58_qwen3_2b_independent_handoff.json",
        "contrast_keys": ("l9_video_minus_text", "l15_text_minus_video"),
    },
    {
        "label": "Qwen3-VL-8B",
        "short": "Q3-8B",
        "color": "#0072B2",
        "layers": (13, 16, 19),
        "total": 36,
        "result": "h56_qwen3_8b_independent_handoff.json",
        "contrast_keys": ("l13_video_minus_text", "l19_text_minus_video"),
    },
    {
        "label": "Qwen3-VL-32B",
        "short": "Q3-32B",
        "color": "#E69F00",
        "layers": (40, 44, 48),
        "total": 64,
        "result": "h53_independent_handoff_coherence.json",
        "contrast_keys": ("l40_video_minus_text", "l48_text_minus_video"),
    },
    {
        "label": "Qwen2.5-VL-7B",
        "short": "Q2.5-7B",
        "color": "#D55E00",
        "layers": (12, 15, 18),
        "total": 28,
        "result": "h510_qwen25_7b_independent_handoff.json",
        "contrast_keys": ("l12_video_minus_text", "l18_text_minus_video"),
    },
]

STAGE_MARKERS = ("o", "D", "s")
STAGE_LABELS = ("Video-dominant", "Joint coherence", "Text-dominant")


def load_results() -> None:
    for model in MODELS:
        path = RESULTS / str(model["result"])
        model["data"] = json.loads(path.read_text(encoding="utf-8"))


def ci_error(item: dict[str, float]) -> np.ndarray:
    return np.array([[item["mean"] - item["ci_low"]], [item["ci_high"] - item["mean"]]])


def draw_topology(ax: plt.Axes) -> None:
    y = np.arange(len(MODELS))
    for row, model in enumerate(MODELS):
        depths = np.array(model["layers"], dtype=float) / float(model["total"])
        ax.plot(depths, [row] * 3, color=model["color"], alpha=0.72, zorder=2)
        for depth, marker, layer in zip(depths, STAGE_MARKERS, model["layers"]):
            ax.scatter(
                depth,
                row,
                marker=marker,
                s=38,
                facecolor=model["color"],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            ax.text(depth, row - 0.20, f"L{layer}", ha="center", va="top", fontsize=6.6)
    ax.set_yticks(y)
    ax.set_yticklabels([str(model["label"]) for model in MODELS])
    ax.invert_yaxis()
    ax.set_xlim(0.22, 0.82)
    ax.set_xticks(np.arange(0.3, 0.81, 0.1))
    ax.set_xlabel("Relative decoder depth")
    ax.set_title("a  Confirmed stage topology", loc="left")
    ax.grid(axis="y", visible=False)
    handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="#555555",
            markeredgecolor="white",
            markersize=5.5,
            label=label,
        )
        for marker, label in zip(STAGE_MARKERS, STAGE_LABELS)
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=1,
        fontsize=6.5,
        handletextpad=0.4,
        borderaxespad=0.3,
    )


def draw_dominance(ax: plt.Axes) -> None:
    x = np.arange(len(MODELS), dtype=float)
    offsets = (-0.10, 0.10)
    markers = ("o", "s")
    labels = ("Video dominance", "Text dominance")
    for model_index, model in enumerate(MODELS):
        data = model["data"]
        for condition_index, key in enumerate(model["contrast_keys"]):
            item = data["handoff_contrasts"][key]
            ax.errorbar(
                x[model_index] + offsets[condition_index],
                item["mean"],
                yerr=ci_error(item),
                fmt=markers[condition_index],
                color=model["color"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                capsize=2.2,
                elinewidth=1.1,
                zorder=3,
            )
    ax.axhline(0.15, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(3.2, 0.165, "threshold", ha="right", va="bottom", fontsize=6.5, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels([str(model["short"]) for model in MODELS], rotation=20, ha="right")
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Original-answer dominance")
    ax.set_title("b  Handoff endpoints", loc="left")
    handles = [
        Line2D([0], [0], marker=marker, color="#555555", linestyle="none", label=label)
        for marker, label in zip(markers, labels)
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.22), ncol=1)


def draw_coherence(ax: plt.Axes) -> None:
    x = np.arange(len(MODELS), dtype=float)
    for model_index, model in enumerate(MODELS):
        item = model["data"]["coherence"]["joint_minus_best_partial"]
        incompatible = int(model["data"]["coherence"]["num_incompatible_resolved"])
        ax.errorbar(
            x[model_index],
            item["mean"],
            yerr=ci_error(item),
            fmt="D",
            color=model["color"],
            markeredgecolor="white",
            markeredgewidth=0.6,
            capsize=2.2,
            elinewidth=1.1,
            zorder=3,
        )
        ax.text(
            x[model_index],
            min(0.66, item["ci_high"] + 0.045),
            f"n={incompatible}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#444444",
        )
    ax.axhline(0.08, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(3.2, 0.091, "threshold", ha="right", va="bottom", fontsize=6.5, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels([str(model["short"]) for model in MODELS], rotation=20, ha="right")
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(0, 0.76)
    ax.set_ylabel("Joint minus best partial")
    ax.set_title("c  Coherence endpoints", loc="left")


def main() -> None:
    load_results()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.0, 2.85),
        gridspec_kw={"width_ratios": [1.45, 1.0, 1.0], "wspace": 0.43},
    )
    draw_topology(axes[0])
    draw_dominance(axes[1])
    draw_coherence(axes[2])
    fig.subplots_adjust(top=0.87, bottom=0.22, left=0.11, right=0.99)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_handoff_topology.{suffix}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
