"""Simulated VL53L5CX 8x8 Time-of-Flight (ToF) depth sensor for MicroDuck.

Matches the hardware VL53L5CX sensor on the real MicroDuck & NVIDIA's November 2026
MicroDuck Obstacle Avoidance cookbook:
  - 8x8 depth grid (64 zones)
  - 45 deg x 45 deg diagonal/planar FOV
  - 0.12 m - 4.0 m effective range
  - 15 Hz nominal update rate (cached between updates at 50 Hz control loop)
  - Mounted on the robot's head body, looking forward along +X in head frame
  - Excludes robot's own geoms from ray hits (never falsely sees its own beak)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class ToFConfig:
    width: int = 8
    height: int = 8
    fov_deg: float = 45.0
    min_range_m: float = 0.12
    max_range_m: float = 4.0
    update_hz: float = 15.0
    mount_offset_local: tuple[float, float, float] = (0.045, 0.0, 0.015)
    mount_pitch_deg: float = 0.0
    noise_std_m: float = 0.012
    edge_dropout_prob: float = 0.05


class VL53L5CXSensor:
    """Raycast-based 8x8 ToF sensor attached to MicroDuck's head body."""

    def __init__(self, model: mujoco.MjModel, cfg: ToFConfig | None = None) -> None:
        self.model = model
        self.cfg = cfg or ToFConfig()

        # Prefer official MJCF <site name="tof"> when present, else fall back to head body
        self.tof_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tof")
        self.body_id = -1
        for candidate in ("head", "bottom_head_shell", "head_pitch", "yaw_roll_motion", "trunk_base"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
            if bid >= 0:
                self.body_id = bid
                break
        if self.body_id < 0:
            self.body_id = min(1, model.nbody - 1)

        # Precompute unit ray directions in sensor-local frame (+X forward, +Y left, +Z up)
        half = math.tan(math.radians(self.cfg.fov_deg * 0.5))
        ys = np.linspace(half, -half, self.cfg.width)
        zs = np.linspace(half, -half, self.cfg.height)
        pitch = math.radians(self.cfg.mount_pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        rot_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)

        dirs = np.zeros((self.cfg.height, self.cfg.width, 3), dtype=np.float64)
        for r, z in enumerate(zs):
            for c, y in enumerate(ys):
                v = np.array([1.0, y, z], dtype=np.float64)
                v /= np.linalg.norm(v)
                dirs[r, c] = rot_pitch @ v
        self._local_dirs = dirs.reshape(-1, 3)

        # Identify robot body subtree so rays ignore self-intersections
        self._robot_root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        if self._robot_root_body < 0:
            self._robot_root_body = self.body_id

        self._last_update_t = -1e9
        self._cached_grid = np.full(
            (self.cfg.height, self.cfg.width), self.cfg.max_range_m, dtype=np.float32
        )
        self._mount_offset = np.array(self.cfg.mount_offset_local, dtype=np.float64)

    def reset(self) -> None:
        self._last_update_t = -1e9
        self._cached_grid.fill(self.cfg.max_range_m)

    def read(
        self,
        data: mujoco.MjData,
        sim_time: float,
        rng: np.random.Generator | None = None,
        force: bool = False,
    ) -> np.ndarray:
        """Return the latest (8, 8) depth grid in meters (updates at `update_hz`)."""
        period = 1.0 / self.cfg.update_hz
        if not force and (sim_time - self._last_update_t) < period - 1e-9:
            return self._cached_grid.copy()

        self._last_update_t = sim_time
        if self.tof_site_id >= 0:
            rot = data.site_xmat[self.tof_site_id].reshape(3, 3)
            if float(np.sum(rot * rot)) < 1e-6:
                mujoco.mj_forward(self.model, data)
                rot = data.site_xmat[self.tof_site_id].reshape(3, 3)
            origin = np.ascontiguousarray(data.site_xpos[self.tof_site_id], dtype=np.float64)
        else:
            rot = data.xmat[self.body_id].reshape(3, 3)
            if float(np.sum(rot * rot)) < 1e-6:
                mujoco.mj_forward(self.model, data)
                rot = data.xmat[self.body_id].reshape(3, 3)
            origin = np.ascontiguousarray(
                data.xpos[self.body_id] + rot @ self._mount_offset, dtype=np.float64
            )
        world_dirs = np.ascontiguousarray(self._local_dirs @ rot.T, dtype=np.float64)

        geomid = np.zeros((1, 1), dtype=np.int32)
        dists = np.full(len(world_dirs), self.cfg.max_range_m, dtype=np.float32)

        for i in range(len(world_dirs)):
            ray_dir = world_dirs[i]
            nrm = float(np.linalg.norm(ray_dir))
            if nrm < 1e-8:
                continue
            d = mujoco.mj_ray(
                self.model,
                data,
                origin,
                ray_dir / nrm,
                None,
                True,
                self._robot_root_body,
                geomid,
            )
            if d > 0.0:
                dists[i] = min(float(d), self.cfg.max_range_m)

        grid = dists.reshape(self.cfg.height, self.cfg.width)

        if rng is not None:
            if self.cfg.noise_std_m > 0.0:
                valid = grid < self.cfg.max_range_m
                grid[valid] += rng.normal(0.0, self.cfg.noise_std_m, size=int(np.sum(valid))).astype(
                    np.float32
                )
            if self.cfg.edge_dropout_prob > 0.0:
                edge_mask = np.zeros_like(grid, dtype=bool)
                edge_mask[0, :] = True
                edge_mask[-1, :] = True
                edge_mask[:, 0] = True
                edge_mask[:, -1] = True
                drop = edge_mask & (rng.random(grid.shape) < self.cfg.edge_dropout_prob)
                grid[drop] = 0.0  # matches Isaac Lab VL53L5CX invalid reading (0.0)

        grid = np.where(grid > 0.0, np.clip(grid, self.cfg.min_range_m, self.cfg.max_range_m), 0.0)
        self._cached_grid[:] = grid
        return self._cached_grid.copy()
