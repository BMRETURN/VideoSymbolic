#!/usr/bin/env python3
"""Build a one-stop markdown report for four experiments (RSA/CMA/Intervention/PCA)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def _safe_get(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt_float(x: Any, nd: int = 4) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "-"


def _fmt_pct(x: Any, nd: int = 2) -> str:
    try:
        return f"{100.0 * float(x):.{nd}f}%"
    except Exception:
        return "-"


def _path_rel(root: Path, path_str: str | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_absolute():
        p = (root / p).resolve()
    try:
        return str(p.relative_to(root))
    except Exception:
        return path_str


def _top_head_text(head: dict[str, Any] | None) -> str:
    if not isinstance(head, dict):
        return "-"
    l = head.get("layer")
    h = head.get("head")
    s = head.get("score")
    if l is None or h is None:
        return "-"
    return f"L{l}-H{h} ({_fmt_float(s, 4)})"


def _read_layer_score_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def _best_metric_row(rows: list[dict[str, Any]], scope: str, metric: str) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -10.0
    for r in rows:
        if r.get("dataset_scope") != scope or r.get("metric") != metric:
            continue
        s_raw = r.get("score")
        if s_raw in {"", None, "None", "nan", "NaN"}:
            continue
        try:
            s = float(s_raw)
        except Exception:
            continue
        if s > best_score:
            best_score = s
            best = r
    return best


def _is_relative_absolute_enabled(config: dict[str, Any], model_keys: list[str], run_root: Path) -> bool:
    cfg_enabled = bool(_safe_get(config, "pipeline", "run_pca_relative_absolute", default=True))
    if not cfg_enabled:
        return False

    for mk in model_keys:
        pca = _load_json(run_root / mk / "pca" / "pca_results.json")
        rel = pca.get("relative_absolute", {}) if isinstance(pca, dict) else {}
        if isinstance(rel, dict) and rel.get("status") == "skipped":
            continue
        all_obj = _safe_get(rel, "all_objects", default={})
        if isinstance(all_obj, dict) and all_obj.get("representative_layers"):
            return True
    return False


def build_four_experiments_report(run_root: Path, config: dict[str, Any] | None = None) -> Path:
    run_root = Path(run_root).resolve()
    if config is None:
        config = _load_json(run_root / "run_meta.json").get("config", {})

    summary_all = _load_json(run_root / "summary_all_models.json")
    model_keys = list(summary_all.keys())
    include_rel_abs = _is_relative_absolute_enabled(config=config, model_keys=model_keys, run_root=run_root)

    controlled_summary = _load_json(run_root / "data_controlled" / "summary.json")

    lines: list[str] = []
    lines.append("# VideoSymbolic 四实验汇报（自动生成）")
    lines.append("")

    # Section 1: setup
    models = config.get("model", {}).get("models", model_keys)
    checkpoints_root = config.get("model", {}).get("checkpoints_root", "")
    pipeline = config.get("pipeline", {})
    lines.append("## 1. 实验设置")
    lines.append("")
    lines.append(f"- 运行目录：`{run_root}`")
    lines.append(f"- 模型：`{models}`")
    lines.append(f"- checkpoints_root：`{checkpoints_root}`")
    lines.append(f"- pipeline：`{pipeline}`")
    lines.append("- 数据：controlled-only（按配置跳过 real），PCA 默认使用 last token")
    if include_rel_abs:
        lines.append("- PCA 范围：mechanism（Figure1b） + relative/absolute（Figure26）")
    else:
        lines.append("- PCA 范围：仅 mechanism（Figure1b），relative/absolute 已跳过")
    lines.append("")

    # Section 2: data audit
    lines.append("## 2. 大规模数据审计")
    lines.append("")
    lr_by_task = controlled_summary.get("left_right_by_task", {}) if isinstance(controlled_summary.get("left_right_by_task", {}), dict) else {}
    if lr_by_task:
        lines.append("### 2.1 任务级 left/right 平衡")
        lines.append("")
        lines.append("| task_type | left | right | total | right_ratio |")
        lines.append("|---|---:|---:|---:|---:|")
        for task in sorted(lr_by_task.keys()):
            row = lr_by_task.get(task, {})
            left = int(row.get("left", 0))
            right = int(row.get("right", 0))
            total = int(row.get("total", left + right))
            ratio = (right / total) if total > 0 else None
            lines.append(f"| {task} | {left} | {right} | {total} | {_fmt_pct(ratio)} |")
        lines.append("")

    motion_dist = controlled_summary.get("motion_template_distribution", {})
    if isinstance(motion_dist, dict) and motion_dist:
        lines.append("### 2.2 轨迹模板分布")
        lines.append("")
        total_motion = int(sum(int(v) for v in motion_dist.values()))
        lines.append("| motion_template | count | ratio |")
        lines.append("|---|---:|---:|")
        for mt in sorted(motion_dist.keys()):
            cnt = int(motion_dist.get(mt, 0))
            ratio = (cnt / total_motion) if total_motion > 0 else None
            lines.append(f"| {mt} | {cnt} | {_fmt_pct(ratio)} |")
        lines.append("")

    motion_by_scn = controlled_summary.get("motion_template_by_scenario", {})
    if isinstance(motion_by_scn, dict) and motion_by_scn:
        lines.append("### 2.3 场景-轨迹联合分布")
        lines.append("")
        templates = sorted({k for scn in motion_by_scn.values() if isinstance(scn, dict) for k in scn.keys()})
        if templates:
            header = "| scenario | " + " | ".join(templates) + " | total |"
            sep = "|---|" + "|".join(["---:" for _ in templates]) + "|---:|"
            lines.append(header)
            lines.append(sep)
            for scn in sorted(motion_by_scn.keys()):
                row = motion_by_scn.get(scn, {}) if isinstance(motion_by_scn.get(scn, {}), dict) else {}
                vals = [int(row.get(mt, 0)) for mt in templates]
                total = sum(vals)
                lines.append(f"| {scn} | " + " | ".join(str(v) for v in vals) + f" | {total} |")
            lines.append("")

    # Section 3: overview table
    lines.append("## 3. 四实验结果总览")
    lines.append("")
    lines.append("| 模型 | Controlled Acc | RSA(Last-Spatial Best) | CMA Top Head(max) | Intervention Flip Acc | PCA Mechanism(temporal/spatial/feature) |")
    lines.append("|---|---:|---|---|---:|---|")

    for mk in model_keys:
        sm = summary_all.get(mk, {}) if isinstance(summary_all.get(mk, {}), dict) else {}
        model_dir = run_root / mk

        ctrl_acc = _safe_get(sm, "controlled_eval", "accuracy", default=None)

        rsa_json = _load_json(model_dir / "rsa_video.json")
        rsa_best = _safe_get(rsa_json, "best_layers", "last_spatial", default={})
        rsa_txt = "-"
        if isinstance(rsa_best, dict) and rsa_best.get("layer") is not None:
            rsa_txt = f"L{rsa_best.get('layer')} ({_fmt_float(rsa_best.get('value'))})"

        head_ranking = _load_json(model_dir / "head_ranking.json")
        cma_top = "-"
        if isinstance(head_ranking, dict):
            max_rows = head_ranking.get("max_across_conditions", [])
            if isinstance(max_rows, list) and max_rows:
                cma_top = _top_head_text(max_rows[0])

        intervention = _load_json(model_dir / "intervention_video.json")
        flip_acc = intervention.get("flip_accuracy")

        pca = _load_json(model_dir / "pca" / "pca_results.json")
        mech_layers = _safe_get(pca, "mechanism", "representative_layers", default={})
        pca_txt = "-"
        if isinstance(mech_layers, dict) and mech_layers:
            pca_txt = (
                f"T={mech_layers.get('temporal', '-')}, "
                f"S={mech_layers.get('spatial', '-')}, "
                f"F={mech_layers.get('feature', '-')}"
            )

        lines.append(
            f"| {mk} | {_fmt_pct(ctrl_acc)} | {rsa_txt} | {cma_top} | {_fmt_pct(flip_acc)} | {pca_txt} |"
        )

    lines.append("")

    # Section 4: PCA detailed
    lines.append("## 4. PCA 详细分析")
    lines.append("")
    lines.append("### 4.1 Figure1b 风格（mechanism）")
    lines.append("")
    lines.append("| 模型 | temporal 代表层 | spatial 代表层 | feature 代表层 | temporal 分离度 | spatial 分离度 | feature 分离度 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    for mk in model_keys:
        pca = _load_json(run_root / mk / "pca" / "pca_results.json")
        mech_layers = _safe_get(pca, "mechanism", "representative_layers", default={})
        mech_scores = _safe_get(pca, "mechanism", "representative_scores", default={})
        lines.append(
            f"| {mk} | {mech_layers.get('temporal', '-')} | {mech_layers.get('spatial', '-')} | "
            f"{mech_layers.get('feature', '-')} | {_fmt_float(mech_scores.get('temporal'))} | "
            f"{_fmt_float(mech_scores.get('spatial'))} | {_fmt_float(mech_scores.get('feature'))} |"
        )

    lines.append("")

    for mk in model_keys:
        pca = _load_json(run_root / mk / "pca" / "pca_results.json")
        figs = _safe_get(pca, "mechanism", "figures", default={})
        if not isinstance(figs, dict):
            continue
        panel = _path_rel(run_root, figs.get("scatter_panel"))
        curve = _path_rel(run_root, figs.get("layer_scores"))
        lines.append(f"- `{mk}` mechanism scatter panel:")
        if panel:
            lines.append(f"![{mk} mechanism scatter]({panel})")
        lines.append(f"- `{mk}` mechanism layer-score curve:")
        if curve:
            lines.append(f"![{mk} mechanism curve]({curve})")
    lines.append("")

    if include_rel_abs:
        lines.append("### 4.2 Figure26 风格（relative / absolute）")
        lines.append("")
        lines.append("| 模型 | AllObjects(relative/absolute/feature) | CentralObject(relative/absolute/feature) |")
        lines.append("|---|---|---|")
        for mk in model_keys:
            pca = _load_json(run_root / mk / "pca" / "pca_results.json")
            all_layers = _safe_get(pca, "relative_absolute", "all_objects", "representative_layers", default={})
            cen_layers = _safe_get(pca, "relative_absolute", "central_object", "representative_layers", default={})
            all_txt = f"R={all_layers.get('relative', '-')}, A={all_layers.get('absolute', '-')}, F={all_layers.get('feature', '-')}"
            cen_txt = f"R={cen_layers.get('relative', '-')}, A={cen_layers.get('absolute', '-')}, F={cen_layers.get('feature', '-')}"
            lines.append(f"| {mk} | {all_txt} | {cen_txt} |")
        lines.append("")

        for mk in model_keys:
            pca = _load_json(run_root / mk / "pca" / "pca_results.json")
            all_figs = _safe_get(pca, "relative_absolute", "all_objects", "figures", default={})
            cen_figs = _safe_get(pca, "relative_absolute", "central_object", "figures", default={})
            if isinstance(all_figs, dict):
                panel = _path_rel(run_root, all_figs.get("scatter_panel"))
                curve = _path_rel(run_root, all_figs.get("layer_scores"))
                if panel:
                    lines.append(f"- `{mk}` Figure26 all-objects scatter:")
                    lines.append(f"![{mk} fig26 all scatter]({panel})")
                if curve:
                    lines.append(f"- `{mk}` Figure26 all-objects layer-score curve:")
                    lines.append(f"![{mk} fig26 all curve]({curve})")
            if isinstance(cen_figs, dict):
                panel = _path_rel(run_root, cen_figs.get("scatter_panel"))
                curve = _path_rel(run_root, cen_figs.get("layer_scores"))
                if panel:
                    lines.append(f"- `{mk}` Figure26 central-object scatter:")
                    lines.append(f"![{mk} fig26 central scatter]({panel})")
                if curve:
                    lines.append(f"- `{mk}` Figure26 central-object layer-score curve:")
                    lines.append(f"![{mk} fig26 central curve]({curve})")
        lines.append("")

    # Section 5: RSA
    lines.append("## 5. RSA 结果与结论")
    lines.append("")
    lines.append("| 模型 | mention-temporal | mention-spatial | mention-attribute | last-temporal | last-spatial | last-attribute | valid_samples |")
    lines.append("|---|---|---|---|---|---|---|---:|")
    for mk in model_keys:
        rsa = _load_json(run_root / mk / "rsa_video.json")
        b = rsa.get("best_layers", {}) if isinstance(rsa.get("best_layers", {}), dict) else {}

        def fmt_pair(item: Any) -> str:
            if not isinstance(item, dict):
                return "-"
            if item.get("layer") is None:
                return "-"
            return f"L{item.get('layer')} ({_fmt_float(item.get('value'))})"

        lines.append(
            f"| {mk} | {fmt_pair(b.get('mention_temporal'))} | {fmt_pair(b.get('mention_spatial'))} | "
            f"{fmt_pair(b.get('mention_attribute'))} | {fmt_pair(b.get('last_temporal'))} | "
            f"{fmt_pair(b.get('last_spatial'))} | {fmt_pair(b.get('last_attribute'))} | {rsa.get('num_valid_samples', 0)} |"
        )
    lines.append("")
    lines.append("结论模板：若 last-spatial / last-attribute 在中后层达到更高相关，说明该层段更强编码空间与属性可分性。")
    lines.append("")

    # Section 6: CMA
    lines.append("## 6. CMA 头部排名与关键层段")
    lines.append("")
    lines.append("| 模型 | temporal_id_retrieval Top1 | temporal_id_selection Top1 | feature_retrieval Top1 | max_across_conditions Top1 |")
    lines.append("|---|---|---|---|---|")
    for mk in model_keys:
        c1 = _load_json(run_root / mk / "cma_video_temporal_id_retrieval.json")
        c2 = _load_json(run_root / mk / "cma_video_temporal_id_selection.json")
        c3 = _load_json(run_root / mk / "cma_video_feature_retrieval.json")
        hr = _load_json(run_root / mk / "head_ranking.json")

        t1 = _top_head_text(c1.get("top_heads", [{}])[0] if isinstance(c1.get("top_heads", []), list) and c1.get("top_heads") else None)
        t2 = _top_head_text(c2.get("top_heads", [{}])[0] if isinstance(c2.get("top_heads", []), list) and c2.get("top_heads") else None)
        t3 = _top_head_text(c3.get("top_heads", [{}])[0] if isinstance(c3.get("top_heads", []), list) and c3.get("top_heads") else None)
        tm = "-"
        if isinstance(hr, dict) and isinstance(hr.get("max_across_conditions", []), list) and hr.get("max_across_conditions"):
            tm = _top_head_text(hr["max_across_conditions"][0])
        lines.append(f"| {mk} | {t1} | {t2} | {t3} | {tm} |")
    lines.append("")

    # Section 7: Intervention
    lines.append("## 7. Intervention 指标与案例")
    lines.append("")
    lines.append("| 模型 | flip_accuracy | num_valid_samples | num_success |")
    lines.append("|---|---:|---:|---:|")
    for mk in model_keys:
        iv = _load_json(run_root / mk / "intervention_video.json")
        lines.append(
            f"| {mk} | {_fmt_pct(iv.get('flip_accuracy'))} | {iv.get('num_valid_samples', 0)} | {iv.get('num_success', 0)} |"
        )
    lines.append("")

    for mk in model_keys:
        iv = _load_json(run_root / mk / "intervention_video.json")
        rows = iv.get("rows", []) if isinstance(iv.get("rows", []), list) else []
        if not rows:
            continue
        lines.append(f"### {mk} Intervention 案例")
        lines.append("")
        lines.append("| group_id | base | flip_target | baseline_parsed | patched_parsed | success |")
        lines.append("|---|---|---|---|---|---|")
        for r in rows[:8]:
            lines.append(
                f"| {r.get('group_id', '')} | {r.get('base_label', '')} | {r.get('flip_label', '')} | "
                f"{r.get('baseline_parsed', '')} | {r.get('patched_parsed', '')} | {r.get('success', False)} |"
            )
        lines.append("")

    # Section 8: paper alignment
    lines.append("## 8. 论文对齐与差异说明")
    lines.append("")
    lines.append("- 对齐点：四实验框架保持 RSA / CMA / Intervention / PCA，PCA 使用全层扫描并自动选代表层。")
    lines.append("- 差异点：本实现为视频扩展版，输入模态与论文图像版存在统计分布差异。")
    lines.append("- 本次运行约束：仅 controlled 管线（按配置 `run_real_eval=false`），并固定两模型。")
    lines.append("- 结果解释建议：优先比较两模型在同一任务下的层位、分离度和干预翻转率，而非仅比较绝对值。")
    lines.append("")

    # Appendix: PCA CSV quick summary
    lines.append("## 附录：PCA 分层分离度（CSV 快速摘要）")
    lines.append("")
    lines.append("| 模型 | scope | metric | best_layer | best_score |")
    lines.append("|---|---|---|---:|---:|")
    for mk in model_keys:
        csv_rows = _read_layer_score_csv(run_root / mk / "pca" / "pca_layer_scores.csv")
        scopes = ["mechanism"]
        if include_rel_abs:
            scopes.extend(["relative_absolute_all", "relative_absolute_central"])
        metrics = ["temporal", "spatial", "feature", "relative", "absolute"]
        for scope in scopes:
            for metric in metrics:
                best = _best_metric_row(csv_rows, scope, metric)
                if best is None:
                    continue
                lines.append(
                    f"| {mk} | {scope} | {metric} | {best.get('layer', '-')} | {_fmt_float(best.get('score'))} |"
                )

    report_path = run_root / "four_experiments_report.md"
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return report_path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build four experiments markdown report")
    p.add_argument("--run_root", type=str, required=True, help="Run root directory")
    p.add_argument("--config", type=str, default="", help="Optional YAML config path")
    return p.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml
    except Exception:
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    return obj if isinstance(obj, dict) else {}


def main() -> int:
    args = _parse_args()
    cfg = _load_yaml(Path(args.config)) if args.config else None
    out = build_four_experiments_report(run_root=Path(args.run_root), config=cfg)
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
