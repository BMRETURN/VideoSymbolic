#!/usr/bin/env python3
"""PCA-oriented dataset builders for video symbolic mechanism analysis."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from data_controlled import BG_RGB, COLOR_RGB, _render_variant, _write_video, ensure_dir, set_seed


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _linear_traj(start: tuple[float, float], end: tuple[float, float], n: int) -> list[tuple[float, float]]:
    return [
        (float(np.interp(i, [0, n - 1], [start[0], end[0]])), float(np.interp(i, [0, n - 1], [start[1], end[1]])))
        for i in range(n)
    ]


def generate_pca_mechanism_dataset(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a balanced mechanism-oriented PCA dataset (temporal/spatial/feature labels).

    Each generated video yields two samples, one for EntityA and one for EntityB, so temporal labels
    are balanced by construction. Spatial labels are balanced via alternating trajectory templates.
    """
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)

    width = int(config.get("width", 224))
    height = int(config.get("height", 224))
    fps = int(config.get("fps", 6))
    num_frames = int(config.get("num_frames", 12))
    num_groups = int(config.get("num_groups", 48))
    camera_modes = list(config.get("camera_modes", ["static", "pan", "jitter"]))
    colors = list(config.get("colors", ["red", "blue", "green", "purple", "orange", "yellow"]))
    if len(camera_modes) == 0:
        raise ValueError("pca.mechanism.camera_modes must not be empty")
    if len(colors) < 2:
        raise ValueError("pca.mechanism.colors must have at least 2 colors")

    ensure_dir(output_dir)
    videos_dir = output_dir / "videos"
    ensure_dir(videos_dir)

    rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    for gi in range(num_groups):
        group_id = f"mech_{gi:04d}"
        camera_mode = camera_modes[gi % len(camera_modes)]
        occlusion = bool(gi % 4 == 0)
        swap_end = bool(gi % 2 == 0)

        color_a = colors[(2 * gi) % len(colors)]
        color_b = colors[(2 * gi + 1) % len(colors)]
        if color_a == color_b:
            color_b = colors[(2 * gi + 2) % len(colors)]

        y_a = int(height * 0.38)
        y_b = int(height * 0.65)
        x_left = int(width * 0.22)
        x_right = int(width * 0.78)

        if swap_end:
            end_a = (x_right, y_a)
            end_b = (x_left, y_b)
        else:
            end_a = (x_left + 8, y_a)
            end_b = (x_right - 8, y_b)
        start_a = (x_left, y_a)
        start_b = (x_right, y_b)

        traj_a = _linear_traj(start_a, end_a, num_frames)
        traj_b = _linear_traj(start_b, end_b, num_frames)
        frames = _render_variant(
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            scenario="object",
            traj_a=traj_a,
            traj_b=traj_b,
            color_a=color_a,
            color_b=color_b,
            camera_mode=camera_mode,
            occlusion=occlusion,
            rng=rng,
        )
        video_path = videos_dir / f"{group_id}.mp4"
        _write_video(video_path, frames, fps=fps)

        final_side_a = "left" if traj_a[-1][0] < width / 2 else "right"
        final_side_b = "left" if traj_b[-1][0] < width / 2 else "right"
        prompt_template = (
            "EntityA is {color_a} and EntityB is {color_b}. "
            "In this video, where is {query} at the final frame? Answer with one word: left or right."
        )
        for query, q_idx, side, color, shape in [
            ("EntityA", 0, final_side_a, color_a, "circle"),
            ("EntityB", 1, final_side_b, color_b, "square"),
        ]:
            row = {
                "sample_id": f"{group_id}_{query.lower()}",
                "group_id": group_id,
                "video_path": str(video_path),
                "prompt": prompt_template.format(color_a=color_a, color_b=color_b, query=query),
                "mention_phrase": query,
                "camera_motion": camera_mode,
                "occlusion": occlusion,
                "target_temporal_id": q_idx,
                "target_spatial_position": 0 if side == "left" else 1,
                "target_spatial_side": side,
                "target_attribute": f"{color}_{shape}",
                "target_color": color,
                "target_shape": shape,
                "scenario_type": "object",
                "num_frames": num_frames,
                "fps": fps,
            }
            rows.append(row)
        group_rows.append(
            {
                "group_id": group_id,
                "video_path": str(video_path),
                "camera_motion": camera_mode,
                "occlusion": occlusion,
                "swap_end": swap_end,
                "entityA": {"color": color_a, "shape": "circle", "final_side": final_side_a},
                "entityB": {"color": color_b, "shape": "square", "final_side": final_side_b},
            }
        )

    manifest_path = output_dir / "pca_mechanism_manifest.jsonl"
    groups_path = output_dir / "pca_mechanism_groups.jsonl"
    write_jsonl(manifest_path, rows)
    write_jsonl(groups_path, group_rows)

    def _count(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in rows:
            v = str(r[key])
            out[v] = out.get(v, 0) + 1
        return out

    summary = {
        "num_groups": len(group_rows),
        "num_samples": len(rows),
        "manifest_path": str(manifest_path),
        "groups_path": str(groups_path),
        "label_distribution": {
            "temporal": _count("target_temporal_id"),
            "spatial": _count("target_spatial_position"),
            "feature": _count("target_attribute"),
        },
    }
    write_json(output_dir / "pca_mechanism_summary.json", summary)
    return summary

def _grid_centers_3x3(width: int, height: int) -> dict[int, tuple[int, int]]:
    xs = [int(width * r) for r in (0.2, 0.5, 0.8)]
    ys = [int(height * r) for r in (0.2, 0.5, 0.8)]
    out = {}
    idx = 0
    for ry in range(3):
        for rx in range(3):
            out[idx] = (xs[rx], ys[ry])
            idx += 1
    return out


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, center: tuple[int, int], color: tuple[int, int, int]) -> None:
    cx, cy = center
    s = 24
    x0, y0, x1, y1 = cx - s, cy - s, cx + s, cy + s
    if shape == "circle":
        draw.ellipse((x0, y0, x1, y1), fill=color)
        return
    if shape == "square":
        draw.rectangle((x0, y0, x1, y1), fill=color)
        return
    if shape == "triangle":
        draw.polygon([(cx, y0), (x0, y1), (x1, y1)], fill=color)
        return
    if shape == "cross":
        t = int(0.35 * s)
        draw.rectangle((cx - t, y0, cx + t, y1), fill=color)
        draw.rectangle((x0, cy - t, x1, cy + t), fill=color)
        return
    draw.rectangle((x0, y0, x1, y1), fill=color)


def _render_static_scene_video(
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    object_layout: dict[str, dict[str, Any]],
) -> None:
    centers = _grid_centers_3x3(width, height)
    img = Image.new("RGB", (width, height), BG_RGB)
    draw = ImageDraw.Draw(img)
    for obj in object_layout.values():
        center = centers[int(obj["abs_pos"])]
        color_rgb = COLOR_RGB[str(obj["color"])]
        _draw_shape(draw, str(obj["shape"]), center, color_rgb)
    frame = np.array(img, dtype=np.uint8)
    frames = np.stack([frame.copy() for _ in range(num_frames)], axis=0)
    _write_video(output_path, frames, fps=fps)


def generate_pca_relative_absolute_dataset(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a Figure-26-style relative-vs-absolute PCA dataset.

    We build four 2x2 arrangements within a 3x3 canvas while keeping Obj0 at absolute center
    (index 4). For each generated scene video, we emit one sample per object.
    """
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)

    width = int(config.get("width", 392))
    height = int(config.get("height", 392))
    fps = int(config.get("fps", 4))
    num_frames = int(config.get("num_frames", 8))
    trials_per_condition = int(config.get("trials_per_condition", 24))

    ensure_dir(output_dir)
    videos_dir = output_dir / "videos"
    ensure_dir(videos_dir)

    obj_ids = ["Obj0", "Obj1", "Obj2", "Obj3"]
    feature_pool = [
        ("red", "circle"),
        ("green", "triangle"),
        ("blue", "square"),
        ("purple", "cross"),
        ("yellow", "circle"),
        ("orange", "square"),
    ]

    # Four 2x2 windows inside 3x3 grid.
    conditions = {
        "cond_tl": {
            "positions": [0, 1, 3, 4],
            "slot_map": {0: "tl", 1: "tr", 3: "bl", 4: "br"},
        },
        "cond_tr": {
            "positions": [1, 2, 4, 5],
            "slot_map": {1: "tl", 2: "tr", 4: "bl", 5: "br"},
        },
        "cond_bl": {
            "positions": [3, 4, 6, 7],
            "slot_map": {3: "tl", 4: "tr", 6: "bl", 7: "br"},
        },
        "cond_br": {
            "positions": [4, 5, 7, 8],
            "slot_map": {4: "tl", 5: "tr", 7: "bl", 8: "br"},
        },
    }

    rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    for cond_name, cond in conditions.items():
        positions = list(cond["positions"])
        slot_map = dict(cond["slot_map"])
        if 4 not in positions:
            raise ValueError(f"{cond_name} must contain center absolute position (4)")

        other_positions = [p for p in positions if p != 4]
        for trial_idx in range(trials_per_condition):
            # Randomize object features every trial so feature labels are non-degenerate
            # (especially for central-object-only analysis).
            sampled_features = rng.sample(feature_pool, k=len(obj_ids))
            trial_feature_map = {obj_id: feat for obj_id, feat in zip(obj_ids, sampled_features)}

            # Obj0 is always central (absolute index 4)
            other_objs = ["Obj1", "Obj2", "Obj3"]
            rng.shuffle(other_objs)
            object_layout: dict[str, dict[str, Any]] = {}
            object_layout["Obj0"] = {
                "abs_pos": 4,
                "relative_pos": slot_map[4],
                "relative_condition": cond_name,
                "color": trial_feature_map["Obj0"][0],
                "shape": trial_feature_map["Obj0"][1],
            }
            for obj_id, pos in zip(other_objs, other_positions):
                object_layout[obj_id] = {
                    "abs_pos": pos,
                    "relative_pos": slot_map[pos],
                    "relative_condition": cond_name,
                    "color": trial_feature_map[obj_id][0],
                    "shape": trial_feature_map[obj_id][1],
                }

            scene_id = f"{cond_name}_{trial_idx:04d}"
            video_path = videos_dir / f"{scene_id}.mp4"
            _render_static_scene_video(
                output_path=video_path,
                width=width,
                height=height,
                fps=fps,
                num_frames=num_frames,
                object_layout=object_layout,
            )
            scene_rows.append(
                {
                    "scene_id": scene_id,
                    "relative_condition": cond_name,
                    "video_path": str(video_path),
                    "objects": object_layout,
                }
            )

            for target_obj_id, target_info in object_layout.items():
                prompt = (
                    "In this video there are Obj0, Obj1, Obj2, Obj3. "
                    f"The target object is {target_obj_id}. "
                    "At the final frame, answer with one token: done."
                )
                rows.append(
                    {
                        "sample_id": f"{scene_id}_{target_obj_id}",
                        "scene_id": scene_id,
                        "video_path": str(video_path),
                        "prompt": prompt,
                        "mention_phrase": target_obj_id,
                        "target_object_id": target_obj_id,
                        "is_central_object": bool(target_obj_id == "Obj0"),
                        "relative_condition": cond_name,
                        "relative_position": str(target_info["relative_pos"]),
                        "absolute_position": int(target_info["abs_pos"]),
                        "feature_label": f"{target_info['color']}_{target_info['shape']}",
                        "target_color": str(target_info["color"]),
                        "target_shape": str(target_info["shape"]),
                        "fps": fps,
                        "num_frames": num_frames,
                    }
                )

    manifest_path = output_dir / "pca_relative_absolute_manifest.jsonl"
    scenes_path = output_dir / "pca_relative_absolute_scenes.jsonl"
    write_jsonl(manifest_path, rows)
    write_jsonl(scenes_path, scene_rows)

    def _count(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in rows:
            v = str(r[key])
            out[v] = out.get(v, 0) + 1
        return out

    central_rows = [x for x in rows if x["is_central_object"]]
    central_cond: dict[str, int] = {}
    for r in central_rows:
        key = str(r["relative_condition"])
        central_cond[key] = central_cond.get(key, 0) + 1

    summary = {
        "num_scenes": len(scene_rows),
        "num_samples": len(rows),
        "manifest_path": str(manifest_path),
        "scenes_path": str(scenes_path),
        "label_distribution": {
            "relative_position": _count("relative_position"),
            "absolute_position": _count("absolute_position"),
            "feature_label": _count("feature_label"),
            "relative_condition_central_only": central_cond,
        },
    }
    write_json(output_dir / "pca_relative_absolute_summary.json", summary)
    return summary
