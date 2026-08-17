#!/usr/bin/env python3
"""Controlled video generation for video symbolic mechanism probing."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


COLOR_RGB = {
    "red": (220, 60, 60),
    "blue": (50, 130, 235),
    "green": (55, 180, 110),
    "yellow": (240, 200, 35),
    "purple": (150, 80, 190),
    "orange": (230, 135, 50),
}

BG_RGB = (255, 255, 255)

MOTION_TEMPLATES = [
    "linear_h",
    "linear_v",
    "diagonal",
    "arc",
    "zigzag",
    "pause_then_move",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _translate_frame(frame: np.ndarray, dx: int, dy: int, fill: tuple[int, int, int]) -> np.ndarray:
    h, w, _ = frame.shape
    out = np.full((h, w, 3), fill, dtype=np.uint8)

    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    src_x1 = min(w, w - dx) if dx >= 0 else w
    src_y1 = min(h, h - dy) if dy >= 0 else h

    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = frame[src_y0:src_y1, src_x0:src_x1]
    return out


'''
static：不动
pan：随帧索引做 -8 到 +8 的水平平移
jitter：使用随机抖动偏移
'''
def _apply_camera_motion(
    frame: np.ndarray,
    mode: str,
    frame_idx: int,
    num_frames: int,
    jitter_offsets: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    if mode == "static":
        return frame
    if mode == "pan":
        if num_frames <= 1:
            return frame
        dx = int(np.interp(frame_idx, [0, num_frames - 1], [-8, 8]))
        return _translate_frame(frame, dx=dx, dy=0, fill=BG_RGB)
    if mode == "jitter":
        if jitter_offsets is None:
            return frame
        dx, dy = jitter_offsets[frame_idx]
        return _translate_frame(frame, dx=dx, dy=dy, fill=BG_RGB)
    return frame


'''
EntityA 画圆，EntityB 画方
'''
def _draw_object(draw: ImageDraw.ImageDraw, center: tuple[float, float], color: str, shape: str) -> None:
    cx, cy = center
    s = 20
    x0, y0, x1, y1 = int(cx - s), int(cy - s), int(cx + s), int(cy + s)
    rgb = COLOR_RGB[color]
    if shape == "circle":
        draw.ellipse((x0, y0, x1, y1), fill=rgb)
    else:
        draw.rectangle((x0, y0, x1, y1), fill=rgb)


'''
人物代理（头+躯干+腿）
'''
def _draw_person_proxy(draw: ImageDraw.ImageDraw, center: tuple[float, float], color: str) -> None:
    cx, cy = center
    rgb = COLOR_RGB[color]
    head_r = 10
    draw.ellipse((cx - head_r, cy - 28 - head_r, cx + head_r, cy - 28 + head_r), fill=rgb)
    draw.rectangle((cx - 8, cy - 20, cx + 8, cy + 12), fill=rgb)
    draw.rectangle((cx - 14, cy + 12, cx - 4, cy + 30), fill=rgb)
    draw.rectangle((cx + 4, cy + 12, cx + 14, cy + 30), fill=rgb)


def _linear_traj(start: tuple[float, float], end: tuple[float, float], n: int) -> list[tuple[float, float]]:
    return [
        (float(np.interp(i, [0, n - 1], [start[0], end[0]])), float(np.interp(i, [0, n - 1], [start[1], end[1]])))
        for i in range(n)
    ]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _normalize_motion_templates(
    templates: list[str] | None,
    weights: list[float] | None,
) -> tuple[list[str], list[float]]:
    out_templates = list(templates or MOTION_TEMPLATES)
    if not out_templates:
        raise ValueError("data.controlled.motion_templates must not be empty")
    unknown = [x for x in out_templates if x not in MOTION_TEMPLATES]
    if unknown:
        raise ValueError(f"Unknown motion templates: {unknown}")

    if weights is None:
        out_weights = [1.0] * len(out_templates)
    else:
        out_weights = [float(x) for x in weights]
        if len(out_weights) != len(out_templates):
            raise ValueError("motion_template_weights length must match motion_templates length")
        if any(x < 0 for x in out_weights):
            raise ValueError("motion_template_weights must be non-negative")
        if sum(out_weights) <= 0:
            raise ValueError("motion_template_weights sum must be positive")
    return out_templates, out_weights


def _build_template_schedule(
    n_groups: int,
    templates: list[str],
    weights: list[float],
    rng: random.Random,
) -> list[str]:
    if n_groups <= 0:
        return []

    seq: list[str] = []
    if n_groups >= len(templates):
        first = list(templates)
        rng.shuffle(first)
        seq.extend(first)
    else:
        seq.extend(rng.sample(templates, k=n_groups))

    remain = n_groups - len(seq)
    if remain > 0:
        seq.extend(rng.choices(templates, weights=weights, k=remain))

    rng.shuffle(seq)
    return seq


def _balanced_schedule(
    n: int,
    a: str,
    b: str,
    rng: random.Random,
    strict_even: bool,
) -> list[str]:
    if strict_even and n % 2 != 0:
        raise ValueError(f"Strict 50/50 requires even count, got {n}")

    out = [a, b] * (n // 2)
    if n % 2 == 1:
        out.append(a if rng.random() < 0.5 else b)
    rng.shuffle(out)
    return out


def _trajectory_from_template(
    template: str,
    start: tuple[float, float],
    end: tuple[float, float],
    n: int,
    rng: random.Random,
    width: int,
    height: int,
    phase: float = 0.0,
) -> list[tuple[float, float]]:
    if n <= 1:
        return [start]

    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)

    x = sx + (ex - sx) * t
    y = sy + (ey - sy) * t

    gate = 4.0 * t * (1.0 - t)  # zero at both ends
    amp_y = float(height * rng.uniform(0.06, 0.16))
    amp_x = float(width * rng.uniform(0.03, 0.10))

    if template == "linear_h":
        pass
    elif template == "linear_v":
        y = y + amp_y * np.sin(2.0 * math.pi * t + phase) * gate
        x = x + 0.25 * amp_x * np.sin(2.0 * math.pi * t + 0.5 * phase) * gate
    elif template == "diagonal":
        y = y + amp_y * (2.0 * t - 1.0) * gate
    elif template == "arc":
        y = y - amp_y * np.sin(math.pi * t)
        x = x + 0.15 * amp_x * np.sin(2.0 * math.pi * t + phase) * gate
    elif template == "zigzag":
        y = y + amp_y * np.sin(6.0 * math.pi * t + phase) * gate
        x = x + 0.18 * amp_x * np.sin(4.0 * math.pi * t + 0.5 * phase) * gate
    elif template == "pause_then_move":
        pause = float(_clamp(0.35 + rng.uniform(-0.05, 0.08), 0.2, 0.6))
        for i, ti in enumerate(t):
            if ti <= pause:
                x[i] = sx
                y[i] = sy
            else:
                tt = (ti - pause) / (1.0 - pause)
                x[i] = sx + (ex - sx) * tt
                y[i] = sy + (ey - sy) * tt
        y = y + 0.35 * amp_y * np.sin(2.0 * math.pi * t + phase) * gate

    x[0], y[0] = sx, sy
    x[-1], y[-1] = ex, ey

    border = 22.0
    out: list[tuple[float, float]] = []
    for i in range(n):
        out.append(
            (
                float(_clamp(float(x[i]), border, width - border)),
                float(_clamp(float(y[i]), border, height - border)),
            )
        )
    out[0] = (sx, sy)
    out[-1] = (ex, ey)
    return out


def _cross_before_middle(traj_a: list[tuple[float, float]], traj_b: list[tuple[float, float]]) -> str:
    mid = max(2, len(traj_a) // 2)
    for t in range(1, mid):
        prev = traj_a[t - 1][0] - traj_b[t - 1][0]
        curr = traj_a[t][0] - traj_b[t][0]
        if prev == 0 or curr == 0 or prev * curr < 0:
            return "yes"
    return "no"


def _write_video(path: Path, frames: np.ndarray, fps: int) -> None:
    ensure_dir(path.parent)
    try:
        import torch
        from torchvision.io import write_video

        write_video(
            str(path),
            torch.from_numpy(frames),
            fps=fps,
            video_codec="h264",
            options={"crf": "20", "preset": "fast"},
        )
        return
    except Exception:
        pass

    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps)
        return
    except Exception as exc:
        raise RuntimeError(f"Failed to write video {path}: {exc}") from exc


def _render_variant(
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    scenario: str,
    traj_a: list[tuple[float, float]],
    traj_b: list[tuple[float, float]],
    color_a: str,
    color_b: str,
    camera_mode: str,
    occlusion: bool,
    object_center: tuple[float, float] | None = None,
    interaction_entity: str | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    if rng is None:
        rng = random.Random(0)
    jitter_offsets = [(rng.randint(-4, 4), rng.randint(-4, 4)) for _ in range(num_frames)]
    frames: list[np.ndarray] = []
    occ_start = num_frames // 2 - 1
    occ_end = occ_start + 2

    for t in range(num_frames):
        img = Image.new("RGB", (width, height), BG_RGB)
        draw = ImageDraw.Draw(img)
        if object_center is not None:
            cx, cy = object_center
            draw.rectangle((cx - 16, cy - 12, cx + 16, cy + 12), fill=COLOR_RGB["yellow"])

        hide_a = occlusion and occ_start <= t < occ_end
        hide_b = False

        if scenario == "object":
            if not hide_a:
                _draw_object(draw, traj_a[t], color_a, shape="circle")
            if not hide_b:
                _draw_object(draw, traj_b[t], color_b, shape="square")
        else:
            if not hide_a:
                _draw_person_proxy(draw, traj_a[t], color_a)
            if not hide_b:
                _draw_person_proxy(draw, traj_b[t], color_b)
            if object_center is not None and interaction_entity in {"EntityA", "EntityB"}:
                active = traj_a[t] if interaction_entity == "EntityA" else traj_b[t]
                if abs(active[0] - object_center[0]) < 20 and abs(active[1] - object_center[1]) < 20:
                    draw.ellipse(
                        (
                            object_center[0] - 20,
                            object_center[1] - 20,
                            object_center[0] + 20,
                            object_center[1] + 20,
                        ),
                        outline=(255, 255, 255),
                        width=2,
                    )

        frame = np.array(img, dtype=np.uint8)
        frame = _apply_camera_motion(frame, camera_mode, t, num_frames, jitter_offsets=jitter_offsets)
        frames.append(frame)
    arr = np.stack(frames, axis=0)
    return arr


def _side_of(x: float, width: int) -> str:
    return "left" if x < width / 2 else "right"


def _build_prompts(
    query_entity: str,
    color_a: str,
    color_b: str,
    scenario: str,
) -> dict[str, str]:
    entity_desc = f"EntityA is {color_a} and EntityB is {color_b}"
    if scenario == "person":
        entity_desc = f"EntityA is person-proxy {color_a} and EntityB is person-proxy {color_b}"
    return {
        "spatial_tracking": (
            f"{entity_desc}. In this video, where is {query_entity} at the final frame? "
            "Answer with one word: left or right."
        ),
        "attribute_tracking": (
            f"{entity_desc}. In this video, what is the color of {query_entity} at the final frame? "
            "Answer with one word."
        ),
        "temporal_order": (
            f"{entity_desc}. In this video, does EntityA cross EntityB before the middle of the video? "
            "Answer with yes or no only."
        ),
        "interaction_id": (
            f"{entity_desc}. In this video, which entity touches the yellow box first? "
            "Answer with EntityA or EntityB only."
        ),
    }


def _left_right_by_task(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        task = str(row.get("task_type", "unknown"))
        side = "left" if int(row.get("target_spatial_position", 0)) == 0 else "right"
        ent = out.setdefault(task, {"left": 0, "right": 0, "total": 0})
        ent[side] += 1
        ent["total"] += 1
    return out


def _motion_distribution(cma_rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    all_dist: dict[str, int] = {}
    by_scenario: dict[str, dict[str, int]] = {}

    for row in cma_rows:
        mt = str(row.get("motion_template", "unknown"))
        sc = str(row.get("scenario_type", "unknown"))
        all_dist[mt] = all_dist.get(mt, 0) + 1
        sc_dist = by_scenario.setdefault(sc, {})
        sc_dist[mt] = sc_dist.get(mt, 0) + 1
    return all_dist, by_scenario


def generate_controlled_dataset(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """
    Generate controlled videos + task manifest + CMA group manifest.
    """
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)

    width = int(config.get("width", 224))
    height = int(config.get("height", 224))
    fps = int(config.get("fps", 6))
    num_frames = int(config.get("num_frames", 12))
    n_obj = int(config.get("num_groups_object", 12))
    n_person = int(config.get("num_groups_person", 12))
    camera_modes = list(config.get("camera_modes", ["static", "pan", "jitter"]))
    colors = list(config.get("colors", ["red", "blue", "green", "purple"]))
    balance_mode = str(config.get("balance_mode", "per_task_strict_50_50")).strip()

    motion_templates, motion_weights = _normalize_motion_templates(
        templates=list(config.get("motion_templates", MOTION_TEMPLATES)),
        weights=config.get("motion_template_weights", None),
    )

    if len(camera_modes) == 0:
        raise ValueError("data.controlled.camera_modes must not be empty")
    if len(colors) < 2:
        raise ValueError("data.controlled.colors must contain at least 2 colors")

    strict_even = balance_mode == "per_task_strict_50_50"

    ensure_dir(output_dir)
    videos_dir = output_dir / "controlled_videos"
    ensure_dir(videos_dir)

    task_rows: list[dict[str, Any]] = []
    cma_rows: list[dict[str, Any]] = []

    group_counter = 0
    for scenario, n_groups in [("object", n_obj), ("person", n_person)]:
        desired_sides = _balanced_schedule(n_groups, "left", "right", rng, strict_even)
        query_entities = _balanced_schedule(n_groups, "EntityA", "EntityB", rng, strict_even)
        template_schedule = _build_template_schedule(n_groups, motion_templates, motion_weights, rng)

        for gi in range(n_groups):
            group_id = f"{scenario}_{group_counter:04d}"
            group_counter += 1

            camera_mode = camera_modes[gi % len(camera_modes)]
            occlusion = bool(gi % 3 == 0)  # 每 3 个 group 里第 1 个开启遮挡
            motion_template = template_schedule[gi]
            query_entity = query_entities[gi]
            desired_side = desired_sides[gi]
            other_side = "left" if desired_side == "right" else "right"

            c1, c2 = colors[(2 * gi) % len(colors)], colors[(2 * gi + 1) % len(colors)]
            if c1 == c2:
                c2 = colors[(2 * gi + 2) % len(colors)]
            color_a, color_b = c1, c2

            x_left = int(width * 0.18)
            x_right = int(width * 0.82)
            center = (int(width * 0.5), int(height * 0.5))

            y_a_base = int(height * (0.34 if scenario == "object" else 0.32))
            y_b_base = int(height * (0.66 if scenario == "object" else 0.68))
            y_jit = int(height * 0.04)
            y_a_start = int(_clamp(y_a_base + rng.randint(-y_jit, y_jit), 28, height - 28))
            y_b_start = int(_clamp(y_b_base + rng.randint(-y_jit, y_jit), 28, height - 28))

            start_a = (x_left + rng.randint(-6, 6), y_a_start)
            start_b = (x_right + rng.randint(-6, 6), y_b_start)

            def _end_y(y0: int) -> int:
                if motion_template == "linear_h":
                    return y0
                if motion_template == "linear_v":
                    return int(_clamp(y0 + rng.choice([-1, 1]) * int(height * 0.22), 28, height - 28))
                if motion_template == "diagonal":
                    return int(_clamp(y0 + rng.choice([-1, 1]) * int(height * 0.14), 28, height - 28))
                return int(_clamp(y0 + rng.randint(-int(height * 0.10), int(height * 0.10)), 28, height - 28))

            if query_entity == "EntityA":
                q_idx = 0
                end_a = (x_left if desired_side == "left" else x_right, _end_y(y_a_start))
                end_b = (x_left if other_side == "left" else x_right, _end_y(y_b_start))
            else:
                q_idx = 1
                end_a = (x_left if other_side == "left" else x_right, _end_y(y_a_start))
                end_b = (x_left if desired_side == "left" else x_right, _end_y(y_b_start))

            traj_a_clean = _trajectory_from_template(
                template=motion_template,
                start=start_a,
                end=end_a,
                n=num_frames,
                rng=rng,
                width=width,
                height=height,
                phase=0.0,
            )
            traj_b_clean = _trajectory_from_template(
                template=motion_template,
                start=start_b,
                end=end_b,
                n=num_frames,
                rng=rng,
                width=width,
                height=height,
                phase=math.pi / 2.0,
            )

            if scenario == "person":
                interaction_entity = "EntityA" if gi % 2 == 0 else "EntityB"
                interact_frame = num_frames // 3
                target_traj = traj_a_clean if interaction_entity == "EntityA" else traj_b_clean
                back_traj = _linear_traj(target_traj[interact_frame], target_traj[-1], num_frames - interact_frame)
                for t in range(interact_frame, min(num_frames, interact_frame + 3)):
                    target_traj[t] = (center[0], center[1])
                for k, t in enumerate(range(interact_frame + 3, num_frames)):
                    target_traj[t] = back_traj[min(k, len(back_traj) - 1)]
            else:
                interaction_entity = None

            variants = {
                "clean": {
                    "traj_a": traj_a_clean,
                    "traj_b": traj_b_clean,
                    "color_a": color_a,
                    "color_b": color_b,
                },
                "swap_id": {
                    "traj_a": traj_b_clean,
                    "traj_b": traj_a_clean,
                    "color_a": color_a,
                    "color_b": color_b,
                },
                "swap_feat": {
                    "traj_a": traj_a_clean,
                    "traj_b": traj_b_clean,
                    "color_a": color_b,
                    "color_b": color_a,
                },
            }

            video_paths: dict[str, Path] = {}
            for role, vv in variants.items():
                frames = _render_variant(
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    fps=fps,
                    scenario=scenario,
                    traj_a=vv["traj_a"],
                    traj_b=vv["traj_b"],
                    color_a=vv["color_a"],
                    color_b=vv["color_b"],
                    camera_mode=camera_mode,
                    occlusion=occlusion,
                    object_center=center if scenario == "person" else None,
                    interaction_entity=interaction_entity,
                    rng=rng,
                )
                path = videos_dir / f"{group_id}_{role}.mp4"
                _write_video(path, frames, fps=fps)
                video_paths[role] = path

            prompts = _build_prompts(query_entity=query_entity, color_a=color_a, color_b=color_b, scenario=scenario)

            final_x_clean = variants["clean"]["traj_a"][-1][0] if q_idx == 0 else variants["clean"]["traj_b"][-1][0]
            final_side_clean = _side_of(final_x_clean, width)
            final_color_clean = variants["clean"]["color_a"] if q_idx == 0 else variants["clean"]["color_b"]
            final_x_swap_id = variants["swap_id"]["traj_a"][-1][0] if q_idx == 0 else variants["swap_id"]["traj_b"][-1][0]
            final_side_swap_id = _side_of(final_x_swap_id, width)
            final_color_swap_feat = variants["swap_feat"]["color_a"] if q_idx == 0 else variants["swap_feat"]["color_b"]
            cross_before_middle = _cross_before_middle(traj_a_clean, traj_b_clean)

            base_common = {
                "group_id": group_id,
                "scenario_type": scenario,
                "camera_motion": camera_mode,
                "occlusion": occlusion,
                "motion_template": motion_template,
                "query_entity": query_entity,
                "target_temporal_id": q_idx,
                "target_spatial_position": 0 if final_side_clean == "left" else 1,
                "target_attribute": final_color_clean,
                "num_frames": num_frames,
                "fps": fps,
                "video_path": str(video_paths["clean"]),
                "mention_phrase": query_entity,
                "entityA_color": color_a,
                "entityB_color": color_b,
            }

            task_rows.append(
                {
                    **base_common,
                    "sample_id": f"{group_id}_spatial",
                    "task_type": "spatial_tracking",
                    "prompt": prompts["spatial_tracking"],
                    "expected_answer": final_side_clean,
                    "answer_space": ["left", "right"],
                    "time_slot": "end",
                }
            )
            task_rows.append(
                {
                    **base_common,
                    "sample_id": f"{group_id}_attribute",
                    "task_type": "attribute_tracking",
                    "prompt": prompts["attribute_tracking"],
                    "expected_answer": final_color_clean,
                    "answer_space": [color_a, color_b],
                    "time_slot": "end",
                }
            )
            task_rows.append(
                {
                    **base_common,
                    "sample_id": f"{group_id}_temporal",
                    "task_type": "temporal_order",
                    "prompt": prompts["temporal_order"],
                    "expected_answer": cross_before_middle,
                    "answer_space": ["yes", "no"],
                    "time_slot": "middle",
                }
            )
            if scenario == "person":
                task_rows.append(
                    {
                        **base_common,
                        "sample_id": f"{group_id}_interaction",
                        "task_type": "interaction_id",
                        "prompt": prompts["interaction_id"],
                        "expected_answer": interaction_entity,
                        "answer_space": ["EntityA", "EntityB"],
                        "time_slot": "middle",
                    }
                )

            cma_rows.append(
                {
                    "group_id": group_id,
                    "scenario_type": scenario,
                    "camera_motion": camera_mode,
                    "occlusion": occlusion,
                    "motion_template": motion_template,
                    "clean_video": str(video_paths["clean"]),
                    "swap_id_video": str(video_paths["swap_id"]),
                    "swap_feat_video": str(video_paths["swap_feat"]),
                    "prompt_retrieval": prompts["spatial_tracking"],
                    "prompt_selection": prompts["spatial_tracking"],
                    "prompt_feature": prompts["attribute_tracking"],
                    "mention_phrase": query_entity,
                    "a1_retrieval": final_side_clean,
                    "a1_star_retrieval": final_side_swap_id,
                    "a1_selection": final_side_clean,
                    "a1_star_selection": final_side_swap_id,
                    "a1_feature": final_color_clean,
                    "a1_star_feature": final_color_swap_feat,
                }
            )

    manifest_path = output_dir / "controlled_manifest.jsonl"
    cma_path = output_dir / "controlled_cma_manifest.jsonl"
    write_jsonl(manifest_path, task_rows)
    write_jsonl(cma_path, cma_rows)

    motion_dist, motion_by_scenario = _motion_distribution(cma_rows)

    summary = {
        "num_task_samples": len(task_rows),
        "num_cma_groups": len(cma_rows),
        "manifest_path": str(manifest_path),
        "cma_manifest_path": str(cma_path),
        "left_right_by_task": _left_right_by_task(task_rows),
        "motion_template_distribution": motion_dist,
        "motion_template_by_scenario": motion_by_scenario,
    }
    with (output_dir / "controlled_generation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
