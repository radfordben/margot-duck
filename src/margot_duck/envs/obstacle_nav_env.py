"""Hierarchical VL53L5CX 8x8 ToF Obstacle Avoidance environment over a frozen walking policy.

Inspired by NVIDIA's November 2026 MicroDuck Obstacle Avoidance Isaac Lab cookbook:
  - Keeps the low-level 61D->14D walking ONNX policy FROZEN (e.g. official `velstand.onnx`
    or your own trained walker).
  - Trains a lightweight high-level navigation/avoidance controller that reads the head-mounted
    VL53L5CX 8x8 ToF depth grid + relative goal vector and outputs velocity commands
    `(vx, vy, vyaw)` within MicroDuck's safe locomotion envelope.
  - High-level policy runs at 10 Hz (5 low-level 50 Hz walker ticks per nav decision).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import onnxruntime as ort

from margot_duck.contract import (
    ACTION_DIM,
    CTRL_DT,
    DECIMATION,
    DEFAULT_POSE,
    JOINT_NAMES,
    NOMINAL_STAND_Z,
    OFFICIAL_POLICIES_DIR,
    PHYSICS_DT,
    build_observation,
    euler_rpy_to_quat,
    quat_rotate_inverse,
    resolve_model_xml,
)
from margot_duck.physics.bam import BamM6Controller
from margot_duck.physics.tof import ToFConfig, VL53L5CXSensor

_GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass
class ObstacleNavConfig:
    walker_onnx: Path | None = None
    num_obstacles: int = 5
    arena_length_m: float = 3.0
    arena_half_width_m: float = 1.2
    goal_radius_m: float = 0.22
    episode_seconds: float = 20.0
    nav_substeps: int = 5  # 50 Hz / 5 = 10 Hz high-level nav decisions
    max_vx: float = 0.35
    max_vy: float = 0.20
    max_vyaw: float = 0.90


def _build_obstacle_scene(num_obstacles: int) -> mujoco.MjModel:
    """Attach movable obstacle boxes around the official MicroDuck groundcontact robot."""
    xml_path = resolve_model_xml("walk")
    spec = mujoco.MjSpec.from_file(str(xml_path))

    # Ensure floor exists
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE or g.name == "floor" for g in spec.geoms):
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [0.0, 0.0, 0.05]
        floor.friction = [1.0, 0.005, 0.0001]

    # Add named static obstacles whose positions are randomized via model.geom_pos on reset
    for i in range(num_obstacles):
        g = spec.worldbody.add_geom()
        g.name = f"obstacle_{i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.10, 0.10, 0.14]
        g.pos = [1.0 + 0.5 * i, 0.4 * ((-1) ** i), 0.14]
        g.rgba = [0.85, 0.35, 0.20, 1.0]
        g.contype = 1
        g.conaffinity = 1

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model


class MicroDuckObstacleNavEnv(gym.Env[np.ndarray, np.ndarray]):
    """High-level 8x8 ToF obstacle-avoidance env driving a frozen 61D->14D walking ONNX."""

    def __init__(self, cfg: ObstacleNavConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ObstacleNavConfig()

        # Resolve frozen walking ONNX policy
        walker_path = self.cfg.walker_onnx
        if walker_path is None:
            for candidate in ("velstand.onnx", "alpha_walking.onnx"):
                p = OFFICIAL_POLICIES_DIR / candidate
                if p.exists():
                    walker_path = p
                    break
        if walker_path is None or not Path(walker_path).exists():
            raise FileNotFoundError(
                "No walking ONNX policy found for MicroDuckObstacleNavEnv. "
                "Run `./scripts/setup.sh` or pass ObstacleNavConfig(walker_onnx=...)."
            )

        self.walker_path = Path(walker_path)
        self._ort_session = ort.InferenceSession(
            str(self.walker_path), providers=["CPUExecutionProvider"]
        )
        self._ort_input_name = self._ort_session.get_inputs()[0].name

        self.model = _build_obstacle_scene(self.cfg.num_obstacles)
        self.data = mujoco.MjData(self.model)
        self.bam = BamM6Controller(self.model, self.data)
        self.tof = VL53L5CXSensor(self.model, cfg=ToFConfig())

        self._joint_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._obstacle_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_{i}")
            for i in range(self.cfg.num_obstacles)
        ]

        # Obs: tof(64) + goal_rel_body_xy(2) + heading_err(1) + cur_twist(3) + prev_cmd(3) = 73D
        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(73,), dtype=np.float32
        )
        # Action: normalized [vx, vy, vyaw] in [-1, 1]
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self._goal_xy = np.array([2.2, 0.0], dtype=np.float32)
        self._last_walk_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._cur_twist = np.zeros(3, dtype=np.float32)
        self._prev_nav_action = np.zeros(3, dtype=np.float32)
        self._nav_steps = 0
        self._max_nav_steps = max(
            1, int(round(self.cfg.episode_seconds / (CTRL_DT * self.cfg.nav_substeps)))
        )

    def _run_walker_tick(self, twist_cmd: np.ndarray) -> bool:
        """Advance low-level frozen walking ONNX policy one 50 Hz tick. Returns True if valid."""
        trunk_quat = self.data.qpos[3:7]
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        proj_grav = quat_rotate_inverse(trunk_quat, _GRAVITY_WORLD)
        q = self.bam.read_encoder_pos().astype(np.float32)
        dq = self.bam.read_encoder_vel().astype(np.float32)

        obs61 = build_observation(
            base_ang_vel=ang_vel,
            projected_gravity=proj_grav,
            joint_pos=q,
            joint_vel=dq,
            last_action=self._last_walk_action,
            twist_cmd=twist_cmd,
        )
        raw_out = self._ort_session.run(None, {self._ort_input_name: obs61[None, :]})[0][0]
        act14 = np.clip(np.asarray(raw_out, dtype=np.float32), -3.0, 3.0)
        self._last_walk_action[:] = act14
        target = DEFAULT_POSE + act14

        for _ in range(DECIMATION):
            self.bam.apply_substep(target, rng=self._rng)
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                return False
        return True

    def _check_obstacle_collision(self) -> bool:
        obs_set = set(self._obstacle_geom_ids)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if int(c.geom1) in obs_set or int(c.geom2) in obs_set:
                return True
        return False

    def _build_nav_obs(self, sim_time: float) -> tuple[np.ndarray, np.ndarray]:
        tof_grid = self.tof.read(self.data, sim_time=sim_time, rng=self._rng)
        tof_norm = (tof_grid.reshape(-1) / self.tof.cfg.max_range_m).astype(np.float32)

        pos_xy = self.data.qpos[0:2]
        goal_delta_world = np.array(
            [self._goal_xy[0] - pos_xy[0], self._goal_xy[1] - pos_xy[1], 0.0], dtype=np.float64
        )
        goal_rel_body = quat_rotate_inverse(self.data.qpos[3:7], goal_delta_world)
        heading_err = math.atan2(float(goal_rel_body[1]), float(goal_rel_body[0]))

        obs = np.concatenate(
            [
                tof_norm,
                np.clip(goal_rel_body[:2] / 3.0, -2.0, 2.0).astype(np.float32),
                np.array([heading_err / math.pi], dtype=np.float32),
                self._cur_twist,
                self._prev_nav_action,
            ]
        ).astype(np.float32)
        return obs, tof_grid

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = (0.0, 0.0, NOMINAL_STAND_Z)
        self.data.qpos[3:7] = euler_rpy_to_quat(0.0, 0.0, 0.0)
        self.data.qpos[self._joint_qpos_ids] = DEFAULT_POSE

        # Sample goal ahead and scatter obstacles between robot and goal
        self._goal_xy[:] = (
            float(self._rng.uniform(1.8, self.cfg.arena_length_m)),
            float(self._rng.uniform(-0.6, 0.6)),
        )
        for gid in self._obstacle_geom_ids:
            if gid >= 0:
                ox = float(self._rng.uniform(0.55, self._goal_xy[0] - 0.35))
                oy = float(
                    self._rng.uniform(-self.cfg.arena_half_width_m, self.cfg.arena_half_width_m)
                )
                self.model.geom_pos[gid] = (ox, oy, 0.14)

        mujoco.mj_forward(self.model, self.data)
        self.bam.reset(initial_target=DEFAULT_POSE)
        self.tof.reset()
        self._last_walk_action.fill(0.0)
        self._cur_twist.fill(0.0)
        self._prev_nav_action.fill(0.0)
        self._nav_steps = 0

        obs, tof_grid = self._build_nav_obs(sim_time=0.0)
        return obs, {"goal_xy": self._goal_xy.tolist(), "tof_min_m": float(np.min(tof_grid))}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        twist_cmd = np.array(
            [
                act[0] * self.cfg.max_vx,
                act[1] * self.cfg.max_vy,
                act[2] * self.cfg.max_vyaw,
            ],
            dtype=np.float32,
        )
        self._cur_twist[:] = twist_cmd

        prev_dist = float(np.linalg.norm(self._goal_xy - self.data.qpos[0:2]))
        collided = False
        valid = True

        for _ in range(self.cfg.nav_substeps):
            valid = self._run_walker_tick(twist_cmd)
            if not valid:
                break
            if self._check_obstacle_collision():
                collided = True

        self._nav_steps += 1
        sim_time = self._nav_steps * self.cfg.nav_substeps * CTRL_DT

        new_dist = float(np.linalg.norm(self._goal_xy - self.data.qpos[0:2]))
        progress = prev_dist - new_dist

        proj_g = quat_rotate_inverse(self.data.qpos[3:7], _GRAVITY_WORLD)
        tilt_deg = math.degrees(math.acos(float(np.clip(-proj_g[2], -1.0, 1.0))))
        fell = (not valid) or tilt_deg > 65.0 or float(self.data.qpos[2]) < 0.075
        reached = new_dist <= self.cfg.goal_radius_m

        obs, tof_grid = self._build_nav_obs(sim_time=sim_time)
        valid_readings = tof_grid[tof_grid > 0.0]
        min_clearance = float(np.min(valid_readings)) if valid_readings.size > 0 else 4.0

        # Clearance-weighted progress reward + smoothness + collision/fall guards
        cmd_delta = float(np.sum((act - self._prev_nav_action) ** 2))
        self._prev_nav_action[:] = act

        reward = 4.0 * progress - 0.05 * cmd_delta
        if min_clearance < 0.25:
            reward -= 0.5 * (0.25 - min_clearance)
        if collided:
            reward -= 3.0
        if fell:
            reward -= 5.0
        if reached:
            reward += 10.0

        terminated = bool(fell or reached or collided)
        truncated = self._nav_steps >= self._max_nav_steps
        info = {
            "sim_time": sim_time,
            "goal_dist_m": new_dist,
            "min_tof_m": min_clearance,
            "collided": collided,
            "fell": fell,
            "reached": reached,
            "twist_cmd": twist_cmd.tolist(),
        }
        return obs, float(reward), terminated, truncated, info
