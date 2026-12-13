"""Learned 73D -> 3D VL53L5CX ToF Obstacle Avoidance policy runner, evaluator, and renderer."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort

from margot_duck.companion.state import PerceptionFrame, clamp_twist
from margot_duck.contract import REPO_ROOT
from margot_duck.deployment.renderer import _build_contact_sheet, _configure_headless_gl
from margot_duck.envs.obstacle_nav_env import MicroDuckObstacleNavEnv, ObstacleNavConfig

DEFAULT_TOF_NAV_ONNX = REPO_ROOT / "policies" / "custom" / "tof-nav-colab" / "tof_nav.onnx"
TOF_NAV_OBS_DIM = 73
TOF_NAV_ACT_DIM = 3

# Measured flat-floor VL53L5CX row-7 range is 0.64-0.69 m (row-6 is 0.85-0.93 m).
DEFAULT_CLIFF_THRESHOLD_M = 1.15


@dataclass(frozen=True)
class CliffStatus:
    """Bottom-row VL53L5CX drop/stairwell guard status."""

    cliff_detected: bool
    floor_range_m: float
    drop_cells: int
    safe_turn_side: str  # "left" | "right" | "none"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_tof_cliff(
    tof_grid: np.ndarray | list[list[float]] | tuple[float, ...] | None,
    *,
    cliff_threshold_m: float = DEFAULT_CLIFF_THRESHOLD_M,
    min_drop_cells: int = 3,
) -> CliffStatus:
    """Detect a table edge or stairwell drop from the bottom rows of an 8x8 VL53L5CX ToF grid.

    On flat ground (sensor z=0.246 m), row 7 reads ~0.64-0.69 m. When a drop opens ahead,
    row-7 center cells jump past `cliff_threshold_m` (default 1.15 m).
    """
    if tof_grid is None:
        return CliffStatus(
            cliff_detected=False,
            floor_range_m=0.66,
            drop_cells=0,
            safe_turn_side="none",
            reason="No ToF grid available",
        )
    arr = np.asarray(tof_grid, dtype=np.float32)
    if arr.size != 64:
        return CliffStatus(
            cliff_detected=False,
            floor_range_m=0.66,
            drop_cells=0,
            safe_turn_side="none",
            reason=f"Invalid ToF size {arr.size}",
        )
    grid = arr.reshape(8, 8)
    row7_center = grid[7, 1:7]
    valid = row7_center[row7_center > 0.05]
    if valid.size == 0:
        return CliffStatus(
            cliff_detected=False,
            floor_range_m=0.66,
            drop_cells=0,
            safe_turn_side="none",
            reason="ToF bottom row uninitialized",
        )

    drop_cells = int(np.sum(valid > cliff_threshold_m))
    floor_range = float(np.median(valid))
    cliff = drop_cells >= int(min_drop_cells)

    # Whichever outer side still sees closer solid floor is safer to turn toward
    left_floor = float(np.mean(grid[7, 0:3]))
    right_floor = float(np.mean(grid[7, 5:8]))
    safe_side = "left" if left_floor <= right_floor else "right"
    reason = (
        f"Drop detected ahead ({drop_cells}/6 bottom cells > {cliff_threshold_m:.2f} m, "
        f"median={floor_range:.2f} m); turn {safe_side}"
        if cliff
        else f"Floor solid ahead (median={floor_range:.2f} m)"
    )
    return CliffStatus(
        cliff_detected=cliff,
        floor_range_m=round(floor_range, 3),
        drop_cells=drop_cells,
        safe_turn_side=safe_side if cliff else "none",
        reason=reason,
    )


class LearnedToFNavigator:
    """Fast CPU ONNX runner for the 73D -> 3D VL53L5CX obstacle-avoidance navigator."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_TOF_NAV_ONNX,
        *,
        max_vx: float = 0.35,
        max_vy: float = 0.20,
        max_vyaw: float = 0.90,
        max_range_m: float = 4.0,
        cliff_guard: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_vyaw = float(max_vyaw)
        self.max_range_m = float(max_range_m)
        self.cliff_guard = bool(cliff_guard)
        self._sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        self._prev_act = np.zeros(TOF_NAV_ACT_DIM, dtype=np.float32)
        self._cur_twist = np.zeros(TOF_NAV_ACT_DIM, dtype=np.float32)

    def reset(self) -> None:
        self._prev_act.fill(0.0)
        self._cur_twist.fill(0.0)

    def predict_action(self, obs73: np.ndarray) -> np.ndarray:
        raw = self._sess.run(None, {self._in_name: obs73.astype(np.float32).reshape(1, TOF_NAV_OBS_DIM)})[0][0]
        act = np.clip(np.asarray(raw, dtype=np.float32), -1.0, 1.0)
        self._prev_act[:] = act
        self._cur_twist[:] = (act[0] * self.max_vx, act[1] * self.max_vy, act[2] * self.max_vyaw)
        return act

    def compute_twist(self, perception: PerceptionFrame) -> tuple[float, float, float]:
        """Compute safe (vx, vy, vyaw) from a live PerceptionFrame with ToF grid & target_xy."""
        if perception.target_xy is None or perception.tof_flat is None or len(perception.tof_flat) != 64:
            return (0.0, 0.0, 0.0)
        if self.cliff_guard:
            cliff = detect_tof_cliff(perception.tof_flat)
            if cliff.cliff_detected:
                turn = 0.60 if cliff.safe_turn_side == "left" else -0.60
                return clamp_twist(0.0, 0.0, turn)

        tof_norm = np.asarray(perception.tof_flat, dtype=np.float32) / self.max_range_m
        dx = float(perception.target_xy[0] - perception.duck_pos_xy[0])
        dy = float(perception.target_xy[1] - perception.duck_pos_xy[1])
        c = math.cos(perception.duck_yaw_rad)
        s = math.sin(perception.duck_yaw_rad)
        rel_x = c * dx + s * dy
        rel_y = -s * dx + c * dy
        heading_err = math.atan2(rel_y, rel_x)

        obs73 = np.concatenate(
            [
                tof_norm,
                np.clip(np.array([rel_x, rel_y], dtype=np.float32) / 3.0, -2.0, 2.0),
                np.array([heading_err / math.pi], dtype=np.float32),
                self._cur_twist,
                self._prev_act,
            ]
        ).astype(np.float32)
        act = self.predict_action(obs73)
        return clamp_twist(
            float(act[0] * self.max_vx),
            float(act[1] * self.max_vy),
            float(act[2] * self.max_vyaw),
        )


@dataclass
class ToFNavEvalSummary:
    controller: str
    episodes: int
    success_rate: float
    collision_rate: float
    fall_rate: float
    mean_final_dist_m: float
    mean_episode_s: float
    p95_inference_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _heuristic_reflex_action(obs73: np.ndarray) -> np.ndarray:
    """Baseline geometric reflex matching RuleBasedDirector's pre-RL obstacle rule."""
    tof = obs73[:64].reshape(8, 8) * 4.0
    mid = tof[2:6, :]
    valid_center = mid[:, 2:6]
    center_d = float(np.min(valid_center[valid_center > 0.0])) if np.any(valid_center > 0.0) else 4.0
    left_d = float(np.mean(mid[:, 0:3]))
    right_d = float(np.mean(mid[:, 5:8]))
    heading_err = float(obs73[66]) * math.pi
    if center_d < 0.34:
        turn = 0.62 if left_d >= right_d else -0.62
        return np.array([0.0, 0.0, turn], dtype=np.float32)
    vyaw = float(np.clip(1.1 * heading_err / 0.90, -0.85, 0.85))
    vx = float(np.clip(0.26 * max(0.0, math.cos(heading_err)) / 0.35, 0.0, 0.80))
    return np.array([vx, 0.0, vyaw], dtype=np.float32)


def evaluate_tof_navigator(
    onnx_path: Path,
    *,
    walker_onnx: Path,
    episodes: int = 12,
    num_obstacles: int = 5,
    seed: int = 100,
) -> dict[str, ToFNavEvalSummary]:
    """Benchmark learned 73D->3D ToF navigator vs heuristic reflex in full BAM M6 MuJoCo."""
    nav = LearnedToFNavigator(onnx_path)
    cfg = ObstacleNavConfig(walker_onnx=walker_onnx, num_obstacles=num_obstacles, episode_seconds=24.0)
    env = MicroDuckObstacleNavEnv(cfg)
    results: dict[str, ToFNavEvalSummary] = {}

    for mode in ("learned_tof_nav", "heuristic_reflex"):
        reached_n = 0
        collided_n = 0
        fell_n = 0
        dists: list[float] = []
        times_s: list[float] = []
        lat_ms: list[float] = []

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            nav.reset()
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                t0 = time.perf_counter()
                if mode == "learned_tof_nav":
                    act = nav.predict_action(obs)
                else:
                    act = _heuristic_reflex_action(obs)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _r, term, trunc, last_info = env.step(act)
                done = term or trunc

            reached_n += int(bool(last_info.get("reached", False)))
            collided_n += int(bool(last_info.get("collided", False)))
            fell_n += int(bool(last_info.get("fell", False)))
            dists.append(float(last_info.get("goal_dist_m", 0.0)))
            times_s.append(float(last_info.get("sim_time", 0.0)))

        results[mode] = ToFNavEvalSummary(
            controller=mode,
            episodes=episodes,
            success_rate=round(reached_n / max(episodes, 1), 3),
            collision_rate=round(collided_n / max(episodes, 1), 3),
            fall_rate=round(fell_n / max(episodes, 1), 3),
            mean_final_dist_m=round(float(np.mean(dists)), 3),
            mean_episode_s=round(float(np.mean(times_s)), 2),
            p95_inference_ms=round(float(np.percentile(lat_ms, 95)) if lat_ms else 0.0, 4),
        )

    return results


def render_tof_nav_rollout(
    onnx_path: Path,
    *,
    walker_onnx: Path,
    out_dir: Path,
    seed: int = 104,
    num_obstacles: int = 5,
    width: int = 640,
    height: int = 360,
) -> dict[str, Any]:
    """Render a full-physics BAM M6 MuJoCo obstacle-course MP4 + 9-frame contact sheet."""
    _configure_headless_gl()
    out_dir = Path(out_dir)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    nav = LearnedToFNavigator(onnx_path)
    cfg = ObstacleNavConfig(walker_onnx=walker_onnx, num_obstacles=num_obstacles, episode_seconds=24.0)
    env = MicroDuckObstacleNavEnv(cfg)
    obs, reset_info = env.reset(seed=seed)

    # Ensure at least obstacle 0 sits squarely along the initial line-of-sight so detour is visually unmistakable
    gx, gy = float(env._goal_xy[0]), float(env._goal_xy[1])
    if len(env._obstacle_geom_ids) > 0 and env._obstacle_geom_ids[0] >= 0:
        env.model.geom_pos[env._obstacle_geom_ids[0]] = (gx * 0.45, gy * 0.45, 0.14)
        mujoco.mj_forward(env.model, env.data)
        obs, _ = env._build_nav_obs(sim_time=0.0)

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 145.0
    cam.elevation = -34.0
    cam.distance = 2.6

    frames: list[np.ndarray] = []
    captions: list[str] = []
    done = False
    last_info: dict[str, Any] = {}

    while not done:
        act = nav.predict_action(obs)
        obs, _r, term, trunc, last_info = env.step(act)
        done = term or trunc

        cam.lookat[:] = (
            float(env.data.qpos[0]) * 0.5 + gx * 0.5,
            float(env.data.qpos[1]) * 0.5 + gy * 0.5,
            0.12,
        )
        renderer.update_scene(env.data, camera=cam)
        rgb = renderer.render()
        frames.append(rgb.copy())
        captions.append(
            f"t={last_info['sim_time']:.1f}s d={last_info['goal_dist_m']:.2f}m "
            f"tof={last_info['min_tof_m']:.2f}m {'GOAL' if last_info['reached'] else ''}"
        )

    renderer.close()

    video_path = media_dir / "preview.mp4"
    imageio.mimsave(str(video_path), frames, fps=10, macro_block_size=1)
    sheet_path = out_dir / "contact_sheet.png"
    sheet_img = _build_contact_sheet(frames, captions)
    sheet_img.save(str(sheet_path))

    return {
        "video": str(video_path),
        "contact_sheet": str(sheet_path),
        "frames": len(frames),
        "goal_xy": reset_info.get("goal_xy"),
        "reached": bool(last_info.get("reached", False)),
        "collided": bool(last_info.get("collided", False)),
        "fell": bool(last_info.get("fell", False)),
        "final_dist_m": round(float(last_info.get("goal_dist_m", 0.0)), 3),
        "sim_time_s": round(float(last_info.get("sim_time", 0.0)), 2),
    }
