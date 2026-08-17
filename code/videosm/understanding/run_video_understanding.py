#!/usr/bin/env python3
"""Phase-1 video symbolic mechanism exploration (understanding models only)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_four_experiments_report import build_four_experiments_report
from data_binding_controlled import generate_temporal_binding_dataset
from data_controlled import generate_controlled_dataset
from data_pca_video import generate_pca_mechanism_dataset, generate_pca_relative_absolute_dataset
from data_real_mybenchmark import build_real_manifest
from data_real_narrativetrack import build_narrativetrack_manifest
from eval_tasks import evaluate_controlled_predictions, evaluate_real_predictions, parse_answer_by_space
from probe_cma_video import build_head_ranking, run_cma_condition_video
from probe_intervention_video import estimate_position_prototypes, run_intervention, save_prototype_bank, select_top_heads
from probe_pca_video import run_video_pca
from probe_rsa_video import run_video_rsa
from video_runner import MODEL_SPECS, VideoModelRunner


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def load_json_value(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError(f"PyYAML is required to load config: {exc}") from exc
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config root must be a mapping.")
    return cfg


def setup_logger(out_dir: Path):
    ensure_dir(out_dir)
    log_path = out_dir / "run.log"

    def _log(msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return _log


def _pipeline_flags(cfg: dict[str, Any]) -> dict[str, bool]:
    p = cfg.get("pipeline", {})
    return {
        # Defaults preserve old behavior when `pipeline` block is absent.
        "run_controlled_eval": bool(p.get("run_controlled_eval", True)),
        "run_rsa": bool(p.get("run_rsa", True)),
        "run_cma": bool(p.get("run_cma", True)),
        "run_intervention": bool(p.get("run_intervention", True)),
        "run_real_eval": bool(p.get("run_real_eval", True)),
        "run_pca": bool(p.get("run_pca", False)),
        "run_pca_relative_absolute": bool(p.get("run_pca_relative_absolute", True)),
        "build_report": bool(p.get("build_report", True)),
    }


def _to_rel(path_str: str | None, root: Path) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    try:
        return str(p.relative_to(root))
    except Exception:
        return str(p)


def _limit(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    x = int(value)
    if x < 0:
        return None
    return x


def _take_rows(rows: list[dict[str, Any]], max_items: int | None) -> list[dict[str, Any]]:
    if max_items is None:
        return rows
    return rows[: max(0, max_items)]


def _summarize_pca_for_model(pca_res: dict[str, Any], model_out: Path) -> dict[str, Any]:
    if pca_res.get("status") != "ok":
        return {
            "status": pca_res.get("status", "error"),
            "error": pca_res.get("error", "Unknown PCA error"),
        }

    mech = pca_res.get("mechanism", {})
    rel = pca_res.get("relative_absolute", {})

    rel_summary: dict[str, Any]
    if isinstance(rel, dict) and rel.get("status") == "skipped":
        rel_summary = {
            "status": "skipped",
            "reason": rel.get("reason", "pipeline.run_pca_relative_absolute=false"),
        }
    else:
        all_obj = rel.get("all_objects", {}) if isinstance(rel, dict) else {}
        central = rel.get("central_object", {}) if isinstance(rel, dict) else {}
        rel_summary = {
            "status": "ok",
            "all_objects": {
                "representative_layers": all_obj.get("representative_layers", {}),
                "representative_scores": all_obj.get("representative_scores", {}),
                "figures": {
                    k: _to_rel(v, model_out) for k, v in all_obj.get("figures", {}).items()
                },
            },
            "central_object": {
                "representative_layers": central.get("representative_layers", {}),
                "representative_scores": central.get("representative_scores", {}),
                "figures": {
                    k: _to_rel(v, model_out) for k, v in central.get("figures", {}).items()
                },
            },
        }

    return {
        "status": "ok",
        "token_strategy": pca_res.get("token_strategy", "last_token"),
        "num_layers_scanned": pca_res.get("num_layers_scanned", 0),
        "layer_scores_csv": _to_rel(pca_res.get("layer_scores_csv"), model_out),
        "mechanism": {
            "representative_layers": mech.get("representative_layers", {}),
            "representative_scores": mech.get("representative_scores", {}),
            "figures": {
                k: _to_rel(v, model_out) for k, v in mech.get("figures", {}).items()
            },
        },
        "relative_absolute": rel_summary,
    }


def _resolve_run_root(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    runtime = cfg.get("runtime", {})

    if args.run_root:
        return Path(args.run_root).resolve()

    resume_root = str(runtime.get("resume_run_root", "")).strip()
    if resume_root:
        return Path(resume_root).resolve()

    exp_name = str(runtime.get("experiment_name", "video_symbolic_understanding"))
    out_dir_cfg = str(runtime.get("output_dir", str(HERE / "outputs")))
    if args.stage in {"prepare", "model", "finalize"}:
        raise ValueError("--run_root is required when stage is prepare/model/finalize.")
    return Path(out_dir_cfg) / f"{exp_name}_{time.strftime('%Y%m%d_%H%M%S')}"


def _prepare_shared_data(
    out_root: Path,
    cfg: dict[str, Any],
    pipeline: dict[str, bool],
    resume: bool,
    log,
) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    controlled_cfg = data_cfg.get("controlled", {})
    real_cfg = data_cfg.get("real", {})
    pca_data_cfg = data_cfg.get("pca", {})

    prepared: dict[str, Any] = {
        "controlled_summary": {},
        "real_summary": {},
        "pca_mechanism_summary": {},
        "pca_relative_summary": {},
    }

    # Controlled
    need_controlled = pipeline["run_controlled_eval"] or pipeline["run_rsa"] or pipeline["run_cma"] or pipeline["run_intervention"]
    ctrl_summary_path = out_root / "data_controlled" / "summary.json"
    if need_controlled:
        if resume and ctrl_summary_path.exists():
            log("loading existing controlled dataset summary (resume=true) ...")
            ctrl_summary = load_json(ctrl_summary_path)
        else:
            log("generating controlled videos + manifest ...")
            generator = str(controlled_cfg.get("generator", "legacy")).strip()
            if generator == "temporal_binding_v2":
                ctrl_summary = generate_temporal_binding_dataset(
                    output_dir=out_root / "data_controlled",
                    config=controlled_cfg,
                )
            else:
                ctrl_summary = generate_controlled_dataset(
                    output_dir=out_root / "data_controlled",
                    config=controlled_cfg,
                )
            write_json(ctrl_summary_path, ctrl_summary)
        prepared["controlled_summary"] = ctrl_summary
    else:
        log("skip controlled dataset generation (all controlled stages disabled)")

    # Real manifest
    real_summary_path = out_root / "data_real" / "summary.json"
    if pipeline["run_real_eval"]:
        if resume and real_summary_path.exists():
            log("loading existing real-data manifest summary (resume=true) ...")
            real_summary = load_json(real_summary_path)
        else:
            real_source = str(real_cfg.get("source", "mybenchmark")).strip().lower()
            if real_source == "narrativetrack":
                log("building real-data manifest from NarrativeTrack ...")
                real_summary = build_narrativetrack_manifest(
                    output_dir=out_root / "data_real",
                    data_root=Path(real_cfg["data_root"]),
                    seed=int(real_cfg.get("seed", 42)),
                    max_samples=int(real_cfg.get("max_samples", -1)),
                    question_types=list(real_cfg.get("question_types", ["binary", "mc", "ordering"])),
                )
            elif real_source == "mybenchmark":
                log("building real-data manifest from Mybenchmark/video_real ...")
                real_summary = build_real_manifest(
                    output_dir=out_root / "data_real",
                    data_root=Path(real_cfg.get("data_root", "/home/storage/wenbinxing/Mybenchmark/video_real")),
                    seed=int(real_cfg.get("seed", 42)),
                    focus_type_ids=list(real_cfg.get("focus_type_ids", [4, 7, 8, 1, 6])),
                    max_per_split=int(real_cfg.get("max_per_split", 80)),
                )
            else:
                raise ValueError(f"Unsupported data.real.source: {real_source}")
            write_json(real_summary_path, real_summary)
        prepared["real_summary"] = real_summary
    else:
        log("skip real-data manifest build (pipeline.run_real_eval=false)")

    # PCA data
    pca_mech_summary_path = out_root / "data_pca" / "mechanism" / "summary.json"
    pca_rel_summary_path = out_root / "data_pca" / "relative_absolute" / "summary.json"
    if pipeline["run_pca"]:
        pca_mech_cfg = pca_data_cfg.get("mechanism", {})
        pca_rel_cfg = pca_data_cfg.get("relative_absolute", {})

        if resume and pca_mech_summary_path.exists():
            log("loading existing PCA mechanism dataset summary (resume=true) ...")
            pca_mech_summary = load_json(pca_mech_summary_path)
        else:
            log("generating PCA mechanism dataset ...")
            pca_mech_summary = generate_pca_mechanism_dataset(
                output_dir=out_root / "data_pca" / "mechanism",
                config=pca_mech_cfg,
            )
            write_json(pca_mech_summary_path, pca_mech_summary)
        prepared["pca_mechanism_summary"] = pca_mech_summary

        if pipeline["run_pca_relative_absolute"]:
            if resume and pca_rel_summary_path.exists():
                log("loading existing PCA relative-vs-absolute dataset summary (resume=true) ...")
                pca_rel_summary = load_json(pca_rel_summary_path)
            else:
                log("generating PCA relative-vs-absolute dataset ...")
                pca_rel_summary = generate_pca_relative_absolute_dataset(
                    output_dir=out_root / "data_pca" / "relative_absolute",
                    config=pca_rel_cfg,
                )
                write_json(pca_rel_summary_path, pca_rel_summary)
            prepared["pca_relative_summary"] = pca_rel_summary
        else:
            log("skip PCA relative-vs-absolute dataset generation (pipeline.run_pca_relative_absolute=false)")
            prepared["pca_relative_summary"] = {
                "status": "skipped",
                "reason": "pipeline.run_pca_relative_absolute=false",
                "manifest_path": "",
            }
    else:
        log("skip PCA dataset generation (pipeline.run_pca=false)")

    write_json(out_root / "shared_data_meta.json", prepared)
    return prepared


def _load_shared_samples(
    out_root: Path,
    pipeline: dict[str, bool],
    log,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    controlled_samples: list[dict[str, Any]] = []
    cma_groups: list[dict[str, Any]] = []
    real_samples: list[dict[str, Any]] = []
    pca_mechanism_samples: list[dict[str, Any]] = []
    pca_relative_samples: list[dict[str, Any]] = []

    if pipeline["run_controlled_eval"] or pipeline["run_rsa"] or pipeline["run_cma"] or pipeline["run_intervention"]:
        ctrl_summary = load_json(out_root / "data_controlled" / "summary.json")
        ctrl_manifest = str(ctrl_summary.get("manifest_path", "")).strip()
        cma_manifest = str(ctrl_summary.get("cma_manifest_path", "")).strip()
        if not ctrl_manifest or not cma_manifest:
            raise FileNotFoundError("Missing controlled summary or manifest paths. Run stage=prepare first.")
        controlled_samples = load_jsonl(Path(ctrl_manifest))
        cma_groups = load_jsonl(Path(cma_manifest))
        log(f"controlled_samples={len(controlled_samples)}, cma_groups={len(cma_groups)}")

    if pipeline["run_real_eval"]:
        real_summary = load_json(out_root / "data_real" / "summary.json")
        real_manifest = str(real_summary.get("manifest_path", "")).strip()
        if not real_manifest:
            raise FileNotFoundError("Missing real summary or manifest path. Run stage=prepare first.")
        real_samples = load_jsonl(Path(real_manifest))
        log(f"real_samples={len(real_samples)}")

    if pipeline["run_pca"]:
        pca_mech_summary = load_json(out_root / "data_pca" / "mechanism" / "summary.json")
        pca_mech_manifest = str(pca_mech_summary.get("manifest_path", "")).strip()
        if not pca_mech_manifest:
            raise FileNotFoundError("Missing PCA mechanism summary or manifest path. Run stage=prepare first.")
        pca_mechanism_samples = load_jsonl(Path(pca_mech_manifest))
        log(f"pca_mechanism_samples={len(pca_mechanism_samples)}")

        if pipeline["run_pca_relative_absolute"]:
            pca_rel_summary = load_json(out_root / "data_pca" / "relative_absolute" / "summary.json")
            pca_rel_manifest = str(pca_rel_summary.get("manifest_path", "")).strip()
            if not pca_rel_manifest:
                raise FileNotFoundError("Missing PCA relative summary or manifest path. Run stage=prepare first.")
            pca_relative_samples = load_jsonl(Path(pca_rel_manifest))
            log(f"pca_relative_samples={len(pca_relative_samples)}")

    return controlled_samples, cma_groups, real_samples, pca_mechanism_samples, pca_relative_samples


def run_single_model(
    model_key: str,
    cfg: dict[str, Any],
    out_root: Path,
    controlled_samples: list[dict[str, Any]],
    cma_groups: list[dict[str, Any]],
    real_samples: list[dict[str, Any]],
    pca_mechanism_samples: list[dict[str, Any]],
    pca_relative_samples: list[dict[str, Any]],
    pipeline: dict[str, bool],
    resume: bool,
    log,
) -> dict[str, Any]:
    model_out = out_root / model_key
    ensure_dir(model_out)

    model_cfg = cfg.get("model", {})
    eval_cfg = cfg.get("evaluation", {})
    rsa_cfg = cfg.get("rsa", {})
    cma_cfg = cfg.get("cma", {})
    intervention_cfg = cfg.get("intervention", {})
    pca_cfg = cfg.get("pca", {})

    summary_path = model_out / "summary.json"
    if resume and summary_path.exists():
        existing = load_json(summary_path)
        if existing.get("status") == "ok":
            log(f"[{model_key}] summary.json already ok; skipping model run (resume=true)")
            return existing

    runner = VideoModelRunner(
        model_key=model_key,
        checkpoint_root=Path(model_cfg["checkpoints_root"]),
        dtype=str(model_cfg.get("dtype", "bfloat16")),
    )

    summary: dict[str, Any] = {
        "model": model_key,
        "checkpoint": str(runner.model_path),
        "status": "ok",
    }

    try:
        log(f"[{model_key}] loading model ...")
        runner.load()
        fps = float(cfg.get("video", {}).get("fps", 1.0))

        # Controlled task evaluation
        if pipeline["run_controlled_eval"]:
            max_ctrl = _limit(eval_cfg.get("max_controlled_samples", 48), default=48)
            prediction_path = model_out / "controlled_predictions.jsonl"
            failure_path = model_out / "controlled_failures.json"
            ctrl_rows = load_jsonl(prediction_path) if resume else []
            if not resume:
                write_jsonl(prediction_path, [])
            completed_ids = {str(x.get("sample_id", "")) for x in ctrl_rows}
            failure_obj = load_json(failure_path) if resume else {}
            failures = failure_obj.get("rows", []) if isinstance(failure_obj.get("rows", []), list) else []
            for row in _take_rows(controlled_samples, max_ctrl):
                if str(row.get("sample_id", "")) in completed_ids:
                    continue
                try:
                    pred = runner.generate(
                        video_path=row["video_path"],
                        text_prompt=row["prompt"],
                        fps=fps,
                        max_new_tokens=int(eval_cfg.get("max_new_tokens", 32)),
                    )
                    parsed = parse_answer_by_space(
                        pred,
                        row.get("answer_space", []),
                        require_completed_thinking=runner.spec.thinking,
                    )
                    result_row = {
                        **row,
                        "prediction": pred,
                        "parsed_answer": parsed,
                        "thinking_completed": ("</think>" in pred) if runner.spec.thinking else None,
                    }
                    ctrl_rows.append(result_row)
                    append_jsonl(prediction_path, result_row)
                except Exception as exc:
                    failures.append(
                        {
                            "sample_id": row.get("sample_id", ""),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    write_json(failure_path, {"rows": failures})
            write_json(failure_path, {"rows": failures})
            controlled_eval = evaluate_controlled_predictions(ctrl_rows)
            write_json(model_out / "controlled_eval.json", controlled_eval)
            summary["controlled_eval"] = controlled_eval
        else:
            summary["controlled_eval"] = {"status": "skipped", "reason": "pipeline.run_controlled_eval=false"}

        # RSA
        if pipeline["run_rsa"]:
            rsa_samples = [
                x
                for x in controlled_samples
                if x.get("task_type") in {"spatial_tracking", "attribute_tracking"}
                and x.get("input_condition", "clean") == "clean"
            ]
            rsa_res = run_video_rsa(
                runner=runner,
                samples=rsa_samples,
                fps=fps,
                max_samples=_limit(rsa_cfg.get("max_samples", 32), default=32),
            )
            write_json(model_out / "rsa_video.json", rsa_res)
            summary["rsa"] = {
                "num_valid_samples": rsa_res.get("num_valid_samples", 0),
                "best_layers": rsa_res.get("best_layers", {}),
            }
            # Backward-compatible alias.
            summary["rsa_video"] = summary["rsa"]
        else:
            summary["rsa"] = {"status": "skipped", "reason": "pipeline.run_rsa=false"}
            summary["rsa_video"] = summary["rsa"]

        # CMA
        head_ranking: dict[str, Any] = {}
        cma_results: dict[str, Any] = {}
        if pipeline["run_cma"]:
            for cond in ["temporal_id_retrieval", "temporal_id_selection", "feature_retrieval"]:
                ckpt_path = model_out / f"cma_ckpt_{cond}.json"
                res = run_cma_condition_video(
                    runner=runner,
                    cma_groups=cma_groups,
                    condition=cond,
                    fps=fps,
                    max_samples=_limit(cma_cfg.get("max_samples", 8), default=8),
                    max_layers=_limit(cma_cfg.get("max_layers", 4), default=4),
                    max_heads=_limit(cma_cfg.get("max_heads", 4), default=4),
                    head_stride=int(cma_cfg.get("head_stride", 1)),
                    checkpoint_path=ckpt_path,
                    save_every_groups=int(cma_cfg.get("checkpoint_every_groups", 10)),
                    resume=resume,
                )
                cma_results[cond] = res
                write_json(model_out / f"cma_video_{cond}.json", res)
            head_ranking = build_head_ranking(cma_results, top_k=int(cma_cfg.get("top_k", 64)))
            write_json(model_out / "head_ranking.json", head_ranking)
            summary["cma"] = {
                cond: {
                    "num_failures": cma_results[cond]["num_failures"],
                    "top_head": cma_results[cond]["top_heads"][0] if cma_results[cond]["top_heads"] else None,
                }
                for cond in cma_results
            }
        else:
            summary["cma"] = {"status": "skipped", "reason": "pipeline.run_cma=false"}

        # Intervention
        if pipeline["run_intervention"]:
            if not head_ranking:
                summary["intervention"] = {
                    "status": "skipped",
                    "reason": "head ranking unavailable (CMA disabled or failed)",
                }
            else:
                cond_name = str(intervention_cfg.get("head_source_condition", "temporal_id_selection"))
                selected_heads = select_top_heads(
                    head_ranking=head_ranking,
                    condition=cond_name,
                    top_k=int(intervention_cfg.get("top_k", 8)),
                )
                if not selected_heads:
                    selected_heads = select_top_heads(
                        head_ranking=head_ranking,
                        condition="max_across_conditions",
                        top_k=int(intervention_cfg.get("top_k", 8)),
                    )
                prototypes = estimate_position_prototypes(
                    runner=runner,
                    cma_groups=cma_groups,
                    selected_heads=selected_heads,
                    fps=fps,
                    max_samples=_limit(intervention_cfg.get("prototype_samples", 24), default=24),
                )
                save_prototype_bank(model_out / "prototype_bank.npz", prototypes)
                intervention_res = run_intervention(
                    runner=runner,
                    cma_groups=cma_groups,
                    selected_heads=selected_heads,
                    prototypes=prototypes,
                    alpha=float(intervention_cfg.get("alpha", 2.0)),
                    fps=fps,
                    max_samples=_limit(intervention_cfg.get("max_samples", 24), default=24),
                )
                write_json(model_out / "intervention_video.json", intervention_res)
                write_json(
                    model_out / "intervention_report.json",
                    {
                        "flip_accuracy": intervention_res.get("flip_accuracy", 0.0),
                        "num_valid_samples": intervention_res.get("num_valid_samples", 0),
                        "head_source_condition": cond_name,
                        "top_k": len(selected_heads),
                        "alpha": float(intervention_cfg.get("alpha", 2.0)),
                    },
                )
                summary["intervention"] = {
                    "flip_accuracy": intervention_res.get("flip_accuracy", 0.0),
                    "num_valid_samples": intervention_res.get("num_valid_samples", 0),
                }
        else:
            summary["intervention"] = {"status": "skipped", "reason": "pipeline.run_intervention=false"}

        # Real-data evaluation
        if pipeline["run_real_eval"]:
            max_real = _limit(eval_cfg.get("max_real_samples", 80), default=80)
            real_prediction_path = model_out / "real_predictions.jsonl"
            real_failure_path = model_out / "real_failures.json"
            real_rows = load_jsonl(real_prediction_path) if resume else []
            completed_real_ids = {str(x.get("sample_id", "")) for x in real_rows}
            if resume and real_failure_path.exists():
                failure_obj = load_json_value(real_failure_path, [])
                if isinstance(failure_obj, list):
                    real_failures = failure_obj
                else:
                    real_failures = failure_obj.get("rows", [])
            else:
                real_failures = []
                write_jsonl(real_prediction_path, [])
            for row in _take_rows(real_samples, max_real):
                sample_id = str(row.get("sample_id", ""))
                if sample_id in completed_real_ids:
                    continue
                try:
                    pred = runner.generate(
                        video_path=row["video_path"],
                        text_prompt=row["prompt"],
                        fps=fps,
                        max_new_tokens=int(eval_cfg.get("max_new_tokens", 32)),
                    )
                    parsed = parse_answer_by_space(
                        pred,
                        row.get("answer_space", []),
                        require_completed_thinking=runner.spec.thinking,
                    )
                    result_row = {**row, "prediction": pred, "parsed_answer": parsed}
                    real_rows.append(result_row)
                    append_jsonl(real_prediction_path, result_row)
                    real_failures = [x for x in real_failures if str(x.get("sample_id", "")) != sample_id]
                    write_json(real_failure_path, real_failures)
                except Exception as exc:
                    failure = {"sample_id": sample_id, "error": f"{type(exc).__name__}: {exc}"}
                    real_failures = [x for x in real_failures if str(x.get("sample_id", "")) != sample_id]
                    real_failures.append(failure)
                    write_json(real_failure_path, real_failures)
            real_eval = evaluate_real_predictions(real_rows)
            real_eval["num_requested"] = len(_take_rows(real_samples, max_real))
            real_eval["num_failures"] = len(real_failures)
            real_eval["parse_rate_over_requested"] = (
                sum(bool(x.get("parsed_answer")) for x in real_rows) / real_eval["num_requested"]
                if real_eval["num_requested"]
                else 0.0
            )
            write_json(model_out / "real_eval.json", real_eval)
            summary["real_eval"] = real_eval
            if real_failures:
                summary["status"] = "partial"
        else:
            summary["real_eval"] = {"status": "skipped", "reason": "pipeline.run_real_eval=false"}

        # PCA
        if pipeline["run_pca"]:
            pca_out = model_out / "pca"
            ensure_dir(pca_out)
            pca_res = run_video_pca(
                runner=runner,
                mechanism_samples=pca_mechanism_samples,
                relative_absolute_samples=pca_relative_samples,
                output_dir=pca_out,
                fps=fps,
                max_mechanism_samples=_limit(pca_cfg.get("max_mechanism_samples", 256), default=256),
                max_relative_samples=_limit(pca_cfg.get("max_relative_samples", 512), default=512),
                run_relative_absolute=pipeline["run_pca_relative_absolute"],
            )
            write_json(pca_out / "pca_results.json", pca_res)
            summary["pca"] = _summarize_pca_for_model(pca_res, model_out)
        else:
            summary["pca"] = {"status": "skipped", "reason": "pipeline.run_pca=false"}

        summary.update(
            {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "num_layers": runner.num_layers,
                "total_text_layers": runner.total_text_layers,
                "num_heads": runner.num_heads,
                "head_dim": runner.head_dim,
            }
        )
        write_json(model_out / "summary.json", summary)
        return summary
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        write_json(model_out / "summary.json", summary)
        return summary
    finally:
        try:
            runner.unload()
        except Exception:
            pass


def _aggregate_all_model_summaries(out_root: Path, model_keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mk in model_keys:
        s = load_json(out_root / mk / "summary.json")
        if s:
            out[mk] = s
    return out


def _write_research_summary(
    out_root: Path,
    cfg: dict[str, Any],
    model_keys: list[str],
    all_summary: dict[str, Any],
) -> Path | None:
    summary_dir_value = str(cfg.get("reporting", {}).get("summary_dir", "")).strip()
    if not summary_dir_value:
        return None

    summary_dir = Path(summary_dir_value).resolve()
    ensure_dir(summary_dir)
    research = cfg.get("research", {})
    run_meta = load_json(out_root / "run_meta.json")
    timestamp = int(run_meta.get("timestamp", time.time()))
    started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))

    lines = [
        f"# {research.get('title', out_root.name)}",
        "",
        f"- Run ID: `{out_root.name}`",
        f"- Started: `{started}`",
        f"- Run root: `{out_root}`",
        f"- Hypothesis: {research.get('hypothesis', 'Not specified')}",
        f"- Prediction: {research.get('prediction', 'Not specified')}",
        f"- Classification: `{research.get('classification', 'exploratory')}`",
        "",
        "## Process",
        "",
        str(research.get("protocol", "See the YAML config and run metadata.")),
        "",
        "## Results",
        "",
        "| Model | Status | Controlled accuracy | Real accuracy | Real completed | Real failures | Intervention flip |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    real_failure_counts: dict[str, int] = {}
    for model_key in model_keys:
        item = all_summary.get(model_key, {})
        controlled = item.get("controlled_eval", {})
        real_eval = item.get("real_eval", {})
        intervention = item.get("intervention", {})
        failure_obj = load_json_value(out_root / model_key / "real_failures.json", [])
        if isinstance(failure_obj, list):
            real_failure_count = len(failure_obj)
        else:
            real_failure_count = len(failure_obj.get("rows", []))
        real_failure_counts[model_key] = real_failure_count
        lines.append(
            "| {model} | {status} | {ctrl_acc} | {real_acc} | {real_total} | {real_failures} | {flip} |".format(
                model=model_key,
                status=item.get("status", "missing"),
                ctrl_acc=controlled.get("accuracy", "n/a"),
                real_acc=real_eval.get("accuracy", "n/a"),
                real_total=real_eval.get("total", "n/a"),
                real_failures=real_failure_count,
                flip=intervention.get("flip_accuracy", "n/a"),
            )
        )

    failed = [
        k
        for k, v in all_summary.items()
        if v.get("status") != "ok" or real_failure_counts.get(k, 0) > 0
    ]
    lines.extend(
        [
            "",
            "## Integrity Checks",
            "",
            f"- Requested models: `{', '.join(model_keys)}`",
            f"- Completed summaries: `{len(all_summary)}/{len(model_keys)}`",
            f"- Failed models: `{', '.join(failed) if failed else 'none'}`",
            f"- Config snapshot: `{out_root / 'run_meta.json'}`",
            f"- Raw aggregate: `{out_root / 'summary_all_models.json'}`",
            "",
            "## Interpretation",
            "",
            str(research.get("interpretation_note", "Pending outer-loop review.")),
            "",
        ]
    )
    summary_path = summary_dir / f"{out_root.name}.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Video symbolic mechanism exploration (understanding track)")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument("--stage", type=str, default="all", choices=["all", "prepare", "model", "finalize"], help="Pipeline stage.")
    p.add_argument("--run_root", type=str, default="", help="Existing run root for prepare/model/finalize split execution.")
    p.add_argument("--model_key", type=str, default="", help="Optional single model key for stage=model.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(Path(args.config))
    pipeline = _pipeline_flags(cfg)

    runtime_cfg = cfg.get("runtime", {})
    resume = bool(runtime_cfg.get("resume", False))

    cuda_visible = str(runtime_cfg.get("cuda_visible_devices", "2"))
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible

    out_root = _resolve_run_root(args, cfg)
    ensure_dir(out_root)
    log = setup_logger(out_root)

    run_meta_path = out_root / "run_meta.json"
    if args.stage in {"all", "prepare"}:
        write_json(
            run_meta_path,
            {
                "timestamp": int(time.time()),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "config_path": str(Path(args.config).resolve()),
                "config": cfg,
                "pipeline_flags": pipeline,
                "stage": args.stage,
            },
        )
    elif not run_meta_path.exists():
        # Allow split-mode stage runs with manual run_root while keeping observability.
        write_json(
            run_meta_path,
            {
                "timestamp": int(time.time()),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "config_path": str(Path(args.config).resolve()),
                "config": cfg,
                "pipeline_flags": pipeline,
                "stage": args.stage,
            },
        )

    log(f"stage={args.stage}")
    log(f"output_root={out_root}")
    log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    log(f"pipeline={pipeline}")
    log(f"resume={resume}")

    model_keys = list(cfg.get("model", {}).get("models", list(MODEL_SPECS.keys())))
    if args.model_key:
        model_keys = [args.model_key]

    if args.stage in {"all", "prepare"}:
        _prepare_shared_data(out_root=out_root, cfg=cfg, pipeline=pipeline, resume=resume, log=log)

    if args.stage in {"all", "model"}:
        controlled_samples, cma_groups, real_samples, pca_mechanism_samples, pca_relative_samples = _load_shared_samples(
            out_root=out_root,
            pipeline=pipeline,
            log=log,
        )

        for mk in model_keys:
            if mk not in MODEL_SPECS:
                log(f"skip unknown model key: {mk}")
                continue
            log(f"=== running model: {mk} ===")
            s = run_single_model(
                model_key=mk,
                cfg=cfg,
                out_root=out_root,
                controlled_samples=controlled_samples,
                cma_groups=cma_groups,
                real_samples=real_samples,
                pca_mechanism_samples=pca_mechanism_samples,
                pca_relative_samples=pca_relative_samples,
                pipeline=pipeline,
                resume=resume,
                log=log,
            )
            log(
                f"[{mk}] status={s.get('status')} "
                f"controlled_acc={s.get('controlled_eval', {}).get('accuracy', None)} "
                f"pca_status={s.get('pca', {}).get('status', 'n/a')}"
            )

    if args.stage in {"all", "finalize"}:
        all_summary = _aggregate_all_model_summaries(out_root=out_root, model_keys=model_keys)
        write_json(out_root / "summary_all_models.json", all_summary)
        log(f"aggregated_models={list(all_summary.keys())}")

        research_summary = _write_research_summary(
            out_root=out_root,
            cfg=cfg,
            model_keys=model_keys,
            all_summary=all_summary,
        )
        if research_summary is not None:
            log(f"research summary generated: {research_summary}")

        if pipeline["build_report"]:
            try:
                report_path = build_four_experiments_report(run_root=out_root, config=cfg)
                log(f"report generated: {report_path}")
            except Exception as exc:
                log(f"report generation failed: {type(exc).__name__}: {exc}")

    log("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
