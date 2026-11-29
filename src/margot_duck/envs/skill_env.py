"""MicroDuckSkillEnv — 61D-obs / 14D-action Gymnasium environment with BAM M6 physics.

Implements the exact official MicroDuck runtime contract:
  - 50 Hz control tick (4 physics substeps at 0.005 s)
  - 61D actor observation in canonical hot-swap order
  - 14D position-offset action (`target = DEFAULT_POSE + action * action_scale`)
  - Exact BAM M6 XL330 actuator model (with optional ±1 deg backlash encoder feedback)
  - Non-accumulating Domain Randomization
  - Forced-spawn support (`standing`, `sitting`, `face_down`, `face_up`)
  - Per-term reward diagnostics with runtime PenaltySignGuard
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from margot_duck.contract import (
    ACTION_DIM,
    BODY_CMD_KEEPALIVE_RANGES,
    BODY_CMD_MAX_ANGLE,
    BODY_CMD_MAX_Z,
    CTRL_DT,
    DECIMATION,
    DEFAULT_POSE,
    HEAD_CMD_FULL_RANGES,
    HEAD_CMD_KEEPALIVE_RANGES,
    JOINT_NAMES,
    NOISE_GRAVITY,
    NOISE_GYRO,
    NOISE_JOINT_POS,
    NOISE_JOINT_VEL,
    NOMINAL_STAND_Z,
    NUM_JOINTS,
    OBS_DIM,
    SEATED_POSE,
    ModelVariant,
    build_observation,
    euler_rpy_to_quat,
    quat_multiply,
    quat_rotate_inverse,
    quat_to_euler_rpy,
)
from margot_duck.physics.bam import BamActuatorConfig, load_microduck_model
from margot_duck.physics.domain_rand import DomainRandomizer, DRConfig
from margot_duck.rewards.registry import RewardFeatures, compute_rewards, validate_reward_weights
from margot_duck.skills.base import SkillSpec, SpawnMode, get_skill

_GRAVITY_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _upgrade_to_backlash(variant: ModelVariant) -> ModelVariant:
    mapping: dict[str, ModelVariant] = {
        "walk": "walk_backlash",
        "groundcontact": "groundcontact_backlash",
        "allcollisions": "allcollisions_backlash",
        "rollers": "rollers_backlash",
    }
    return mapping.get(variant, variant)


class MicroDuckSkillEnv(gym.Env[np.ndarray, np.ndarray]):
    """Unified CPU-MuJoCo RL environment for all registered MicroDuck skills."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        skill: str | SkillSpec = "walk",
        *,
        model_variant: ModelVariant | None = None,
        backlash: bool = False,
        use_bam: bool = True,
        bam_cfg: BamActuatorConfig | None = None,
        dr_preset: str | None = None,
        dr_cfg: DRConfig | None = None,
        reward_weight_overrides: dict[str, float] | None = None,
        forced_spawn: SpawnMode | None = None,
        fixed_twist: tuple[float, float, float] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.skill = get_skill(skill) if isinstance(skill, str) else skill
        self.render_mode = render_mode
        self.forced_spawn = forced_spawn
        self.fixed_twist = (
            np.array(fixed_twist, dtype=np.float32) if fixed_twist is not None else None
        )

        # Merge reward weights and enforce sign invariants immediately
        self.reward_weights = dict(self.skill.reward_weights)
        if reward_weight_overrides:
            self.reward_weights.update(reward_weight_overrides)
        validate_reward_weights(self.reward_weights)

        variant = model_variant or self.skill.model_variant
        if backlash:
            variant = _upgrade_to_backlash(variant)
        self.model_variant: ModelVariant = variant

        self.model, self.data, self.bam = load_microduck_model(
            variant=variant, bam_cfg=bam_cfg, use_bam=use_bam
        )

        # Resolve DR config
        if dr_cfg is not None:
            resolved_dr = dr_cfg
        else:
            preset = dr_preset or self.skill.dr_preset
            if preset == "none":
                resolved_dr = DRConfig.disabled()
            elif preset == "light":
                resolved_dr = DRConfig.light()
            else:
                resolved_dr = DRConfig.sim2real()
        self.dr = DomainRandomizer(self.model, self.bam, cfg=resolved_dr)

        # Resolve joint/body/geom/site IDs
        self._joint_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._joint_dof_ids = np.array(
            [
                self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._trunk_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base"
        )
        if self._trunk_body_id < 0:
            self._trunk_body_id = 1

        self._foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision"),
        ]
        self._foot_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot"),
        ]
        # Fallback to foot bodies if sites are absent in a variant
        self._foot_body_ids = [
            int(self.model.geom_bodyid[gid]) if gid >= 0 else self._trunk_body_id
            for gid in self._foot_geom_ids
        ]
        self._floor_geom_ids = {
            gid
            for gid in range(self.model.ngeom)
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE
            or (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "") == "floor"
        }

        # Spaces matching 61D / 14D contract
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-3.0, high=3.0, shape=(ACTION_DIM,), dtype=np.float32
        )

        # Episode state
        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self._max_steps = max(1, int(round(self.skill.episode_seconds / CTRL_DT)))
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._twist_cmd = np.zeros(3, dtype=np.float32)
        self._head_cmd = np.zeros(4, dtype=np.float32)
        self._body_cmd = np.zeros(6, dtype=np.float32)
        self._next_cmd_resample_t = 0.0
        self._slew_progress = 0.0
        self._foot_air_time = np.zeros(2, dtype=np.float32)
        self._prev_foot_contacts = np.array([True, True], dtype=bool)
        self._prev_upright_cos = 1.0
        self._prev_lin_vel_z = 0.0
        self._renderer: mujoco.Renderer | None = None

    # -----------------------------------------------------------------------
    # Public helpers for teleop / studio / evaluator
    # -----------------------------------------------------------------------

    def set_command(
        self,
        twist: tuple[float, float, float] | np.ndarray | None = None,
        head: tuple[float, float, float, float] | np.ndarray | None = None,
        body: tuple[float, float, float, float, float, float] | np.ndarray | None = None,
    ) -> None:
        if twist is not None:
            self._twist_cmd[:] = np.asarray(twist, dtype=np.float32)
        if head is not None:
            self._head_cmd[:] = np.asarray(head, dtype=np.float32)
        if body is not None:
            self._body_cmd[:] = np.asarray(body, dtype=np.float32)

    def apply_external_push(self, dvx: float, dvy: float, dvz: float = 0.0) -> None:
        self.data.qvel[0] += dvx
        self.data.qvel[1] += dvy
        self.data.qvel[2] += dvz

    # -----------------------------------------------------------------------
    # Spawn & command sampling
    # -----------------------------------------------------------------------

    def _apply_spawn(self, mode: SpawnMode) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0

        # Zero backlash joints if present
        if self.bam is not None and self.bam.has_backlash:
            for qid in self.bam.backlash_qpos_ids:
                if qid >= 0:
                    self.data.qpos[qid] = 0.0

        yaw = float(self._rng.uniform(-math.pi, math.pi)) if self.dr.cfg.enabled else 0.0

        if mode == "standing":
            self.data.qpos[0:3] = (0.0, 0.0, NOMINAL_STAND_Z)
            roll = float(self._rng.uniform(-0.04, 0.04)) if self.dr.cfg.enabled else 0.0
            pitch = float(self._rng.uniform(-0.04, 0.04)) if self.dr.cfg.enabled else 0.0
            self.data.qpos[3:7] = euler_rpy_to_quat(roll, pitch, yaw)
            q_init = DEFAULT_POSE.copy()
            if self.dr.cfg.enabled:
                q_init += self._rng.uniform(-0.03, 0.03, size=NUM_JOINTS).astype(np.float32)
            self.data.qpos[self._joint_qpos_ids] = q_init
        elif mode == "sitting":
            self.data.qpos[0:3] = (0.0, 0.0, 0.072)
            self.data.qpos[3:7] = euler_rpy_to_quat(0.0, 0.0, yaw)
            self.data.qpos[self._joint_qpos_ids] = SEATED_POSE
        elif mode == "face_down":
            self.data.qpos[0:3] = (0.0, 0.0, 0.075)
            self.data.qpos[3:7] = euler_rpy_to_quat(0.0, math.radians(85.0), yaw)
            self.data.qpos[self._joint_qpos_ids] = DEFAULT_POSE
        elif mode == "face_up":
            self.data.qpos[0:3] = (0.0, 0.0, 0.075)
            self.data.qpos[3:7] = euler_rpy_to_quat(0.0, math.radians(-85.0), yaw)
            self.data.qpos[self._joint_qpos_ids] = DEFAULT_POSE
        else:
            raise ValueError(f"Unsupported spawn mode: {mode!r}")

        mujoco.mj_forward(self.model, self.data)

        # For forced ground spawns, let gravity settle for 0.15 s so contact is real
        if mode in ("face_down", "face_up", "sitting"):
            target = self.data.qpos[self._joint_qpos_ids].copy()
            for _ in range(30):
                if self.bam is not None:
                    self.bam.apply_substep(target, rng=None)
                elif self.model.nu >= NUM_JOINTS:
                    self.data.ctrl[:NUM_JOINTS] = target
                mujoco.mj_step(self.model, self.data)
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def _sample_commands(self) -> None:
        cp = self.skill.command_profile
        if self.fixed_twist is not None:
            self._twist_cmd[:] = self.fixed_twist
        elif cp.mode == "zero" or cp.mode == "body_pose":
            self._twist_cmd.fill(0.0)
        elif cp.mode == "posture_flag":
            # twist[0] = 1.0 (sit) or 0.0 (stand), matching official alpha_sitstand
            sit_flag = 1.0 if self._rng.random() < 0.5 else 0.0
            self._twist_cmd[:] = (sit_flag, 0.0, 0.0)
        elif cp.mode == "sprint":
            vx = float(self._rng.uniform(*cp.lin_vel_x))
            self._twist_cmd[:] = (vx, 0.0, 0.0)
        else:  # velocity or velstand
            u = float(self._rng.random())
            if u < cp.standing_prob:
                self._twist_cmd.fill(0.0)
            elif u < cp.standing_prob + cp.turn_in_place_prob:
                lo, hi = cp.ang_vel_z
                mag = float(self._rng.uniform(0.4 * max(abs(lo), abs(hi)), max(abs(lo), abs(hi))))
                sign = -1.0 if self._rng.random() < 0.5 else 1.0
                self._twist_cmd[:] = (0.0, 0.0, sign * mag)
            else:
                vx = float(self._rng.uniform(*cp.lin_vel_x))
                vy = float(self._rng.uniform(*cp.lin_vel_y))
                wz = float(self._rng.uniform(*cp.ang_vel_z))
                self._twist_cmd[:] = (vx, vy, wz)

        # Head pose command (full or keep-alive tiny noise so neurons stay alive)
        head_ranges = HEAD_CMD_FULL_RANGES if cp.sample_head_pose else HEAD_CMD_KEEPALIVE_RANGES
        for i, (lo, hi) in enumerate(head_ranges):
            self._head_cmd[i] = float(self._rng.uniform(lo, hi)) if self.dr.cfg.enabled else 0.0

        # Body pose command
        if cp.sample_body_pose and float(np.linalg.norm(self._twist_cmd)) < 0.02:
            self._body_cmd[0:2] = 0.0
            self._body_cmd[2] = float(self._rng.uniform(-BODY_CMD_MAX_Z * 0.6, BODY_CMD_MAX_Z * 0.6))
            self._body_cmd[3] = float(self._rng.uniform(-BODY_CMD_MAX_ANGLE * 0.35, BODY_CMD_MAX_ANGLE * 0.35))
            self._body_cmd[4] = float(self._rng.uniform(-BODY_CMD_MAX_ANGLE * 0.35, BODY_CMD_MAX_ANGLE * 0.35))
            self._body_cmd[5] = 0.0
        else:
            for i, (lo, hi) in enumerate(BODY_CMD_KEEPALIVE_RANGES):
                self._body_cmd[i] = (
                    float(self._rng.uniform(lo, hi)) if self.dr.cfg.enabled else 0.0
                )

        sim_t = self._step_count * CTRL_DT
        self._next_cmd_resample_t = sim_t + float(self._rng.uniform(*cp.resample_s))

    # -----------------------------------------------------------------------
    # Sensing, observation & feature extraction
    # -----------------------------------------------------------------------

    def _read_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.bam is not None:
            q = self.bam.read_encoder_pos().astype(np.float32)
            dq = self.bam.read_encoder_vel().astype(np.float32)
        else:
            q = self.data.qpos[self._joint_qpos_ids].astype(np.float32)
            dq = self.data.qvel[self._joint_dof_ids].astype(np.float32)
        return q, dq

    def _compute_obs(self, add_noise: bool = True) -> np.ndarray:
        trunk_quat = self.data.qpos[3:7]
        imu_quat = quat_multiply(trunk_quat, self.dr.imu_offset_quat)
        ang_vel = self.data.qvel[3:6].astype(np.float32)
        proj_grav = quat_rotate_inverse(imu_quat, _GRAVITY_WORLD)

        q, dq = self._read_joint_state()
        q_obs = q + self.dr.encoder_bias

        nscale = self.dr.cfg.obs_noise_scale if add_noise else 0.0
        if nscale > 0.0:
            ang_vel = ang_vel + self._rng.uniform(-NOISE_GYRO, NOISE_GYRO, 3).astype(np.float32) * nscale
            proj_grav = (
                proj_grav
                + self._rng.uniform(-NOISE_GRAVITY, NOISE_GRAVITY, 3).astype(np.float32) * nscale
            )
            q_obs = (
                q_obs
                + self._rng.uniform(-NOISE_JOINT_POS, NOISE_JOINT_POS, NUM_JOINTS).astype(np.float32)
                * nscale
            )
            dq = (
                dq
                + self._rng.uniform(-NOISE_JOINT_VEL, NOISE_JOINT_VEL, NUM_JOINTS).astype(np.float32)
                * nscale
            )

        return build_observation(
            base_ang_vel=ang_vel,
            projected_gravity=proj_grav,
            joint_pos=q_obs,
            joint_vel=dq,
            last_action=self._last_action,
            twist_cmd=self._twist_cmd,
            head_cmd=self._head_cmd,
            body_cmd=self._body_cmd,
        )

    def _detect_contacts(self) -> tuple[np.ndarray, int]:
        foot_contacts = np.zeros(2, dtype=bool)
        self_collisions = 0
        for c_idx in range(self.data.ncon):
            c = self.data.contact[c_idx]
            g1, g2 = int(c.geom1), int(c.geom2)
            g1_floor = g1 in self._floor_geom_ids
            g2_floor = g2 in self._floor_geom_ids
            if g1_floor or g2_floor:
                other = g2 if g1_floor else g1
                if other == self._foot_geom_ids[0]:
                    foot_contacts[0] = True
                elif other == self._foot_geom_ids[1]:
                    foot_contacts[1] = True
            else:
                # Contact between two non-floor robot geoms
                self_collisions += 1
        return foot_contacts, self_collisions

    def _foot_kinematics(self) -> tuple[np.ndarray, np.ndarray]:
        heights = np.zeros(2, dtype=np.float32)
        xy_speeds = np.zeros(2, dtype=np.float32)
        vel6 = np.zeros(6, dtype=np.float64)
        for i in range(2):
            sid = self._foot_site_ids[i]
            if sid >= 0:
                heights[i] = max(0.0, float(self.data.site_xpos[sid, 2]))
                mujoco.mj_objectVelocity(
                    self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, sid, vel6, 0
                )
            else:
                bid = self._foot_body_ids[i]
                heights[i] = max(0.0, float(self.data.xpos[bid, 2]) - 0.015)
                mujoco.mj_objectVelocity(
                    self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0
                )
            xy_speeds[i] = float(math.hypot(vel6[3], vel6[4]))
        return heights, xy_speeds

    # -----------------------------------------------------------------------
    # Gymnasium API
    # -----------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        spawn_mode: SpawnMode = opts.get("spawn_mode") or self.forced_spawn or self.skill.spawn_modes[
            int(self._rng.integers(0, len(self.skill.spawn_modes)))
        ]

        dr_info = self.dr.randomize_episode(self._rng)
        self._apply_spawn(spawn_mode)

        init_q = self.data.qpos[self._joint_qpos_ids].copy()
        if self.bam is not None:
            self.bam.reset(initial_target=init_q)

        self._step_count = 0
        self._last_action.fill(0.0)
        self._prev_action.fill(0.0)
        self._foot_air_time.fill(0.0)
        self._prev_foot_contacts[:] = self._detect_contacts()[0]
        proj_g = quat_rotate_inverse(self.data.qpos[3:7], _GRAVITY_WORLD)
        self._prev_upright_cos = -float(proj_g[2])
        self._prev_lin_vel_z = float(self.data.qvel[2])
        self._slew_progress = 1.0 if spawn_mode == "sitting" else 0.0

        self._sample_commands()
        obs = self._compute_obs(add_noise=True)
        return obs, {"spawn_mode": spawn_mode, **dr_info}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -3.0, 3.0)
        self._prev_action[:] = self._last_action
        self._last_action[:] = act

        target_pos = DEFAULT_POSE + act * float(self.skill.action_scale)
        sim_time = self._step_count * CTRL_DT

        # Periodic command resampling
        if sim_time >= self._next_cmd_resample_t and self.fixed_twist is None:
            self._sample_commands()

        # Update slewed sit<->stand target (constant-rate 2.0 s ramp — no jackpot!)
        if self.skill.command_profile.mode == "posture_flag":
            goal = 1.0 if self._twist_cmd[0] >= 0.5 else 0.0
            max_delta = CTRL_DT / 2.0
            self._slew_progress += float(np.clip(goal - self._slew_progress, -max_delta, max_delta))

        # Random velocity pushes
        self.dr.maybe_apply_push(self.data, sim_time, self._rng)

        # Step physics for DECIMATION substeps (4 x 5 ms = 20 ms -> 50 Hz)
        peak_impact_az = 0.0
        peak_torque = 0.0
        nan_detected = False

        for _ in range(DECIMATION):
            vz_before = float(self.data.qvel[2])
            if self.bam is not None:
                tau = self.bam.apply_substep(target_pos, rng=self._rng)
                peak_torque = max(peak_torque, float(np.max(np.abs(tau))))
            elif self.model.nu >= NUM_JOINTS:
                self.data.ctrl[:NUM_JOINTS] = target_pos
            mujoco.mj_step(self.model, self.data)
            if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
                nan_detected = True
                break
            az = abs(float(self.data.qvel[2]) - vz_before) / self.model.opt.timestep
            peak_impact_az = max(peak_impact_az, az)

        self._step_count += 1
        sim_time = self._step_count * CTRL_DT

        if nan_detected:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            return obs, -10.0, True, False, {
                "nan_detected": True,
                "fell": True,
                "sim_time": sim_time,
                "trunk_z": 0.0,
                "tilt_deg": 180.0,
                "peak_torque_nm": peak_torque,
                "impact_accel_z": peak_impact_az,
                "reward_terms": {},
            }

        # Extract true physical state for rewards & telemetry
        trunk_pos = self.data.qpos[0:3].copy()
        trunk_quat = self.data.qpos[3:7].copy()
        trunk_rpy = quat_to_euler_rpy(trunk_quat)
        lin_vel_body = quat_rotate_inverse(trunk_quat, self.data.qvel[0:3])
        ang_vel_body = self.data.qvel[3:6].astype(np.float32)
        proj_grav = quat_rotate_inverse(trunk_quat, _GRAVITY_WORLD)

        q_enc, dq_enc = self._read_joint_state()
        foot_contacts, self_collisions = self._detect_contacts()
        foot_heights, foot_xy_speeds = self._foot_kinematics()

        just_landed = foot_contacts & (~self._prev_foot_contacts)
        last_air = self._foot_air_time.copy()
        self._foot_air_time = np.where(foot_contacts, 0.0, self._foot_air_time + CTRL_DT)
        self._prev_foot_contacts[:] = foot_contacts

        applied_tau = (
            self.bam.applied_torque.astype(np.float32)
            if self.bam is not None
            else np.zeros(NUM_JOINTS, dtype=np.float32)
        )

        features = RewardFeatures(
            trunk_pos=trunk_pos,
            trunk_quat=trunk_quat,
            trunk_rpy=trunk_rpy,
            lin_vel_body=lin_vel_body,
            ang_vel_body=ang_vel_body,
            projected_gravity=proj_grav,
            prev_upright_cos=self._prev_upright_cos,
            joint_pos=q_enc,
            joint_vel=dq_enc,
            action=act,
            prev_action=self._prev_action,
            applied_torque=applied_tau,
            foot_contacts=foot_contacts,
            foot_air_time=self._foot_air_time,
            foot_just_landed=just_landed,
            foot_last_air_time=last_air,
            foot_heights=foot_heights,
            foot_xy_speeds=foot_xy_speeds,
            impact_accel_z=peak_impact_az,
            self_collision_count=self_collisions,
            twist_cmd=self._twist_cmd,
            head_cmd=self._head_cmd,
            body_cmd=self._body_cmd,
            sim_time=sim_time,
            step_dt=CTRL_DT,
            slew_progress=self._slew_progress,
        )

        reward, breakdown = compute_rewards(
            features, self.reward_weights, self.skill.reward_params, strict_sign_check=True
        )
        self._prev_upright_cos = -float(proj_grav[2])

        # Fall & truncation checks
        upright_cos = float(np.clip(-proj_grav[2], -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(upright_cos))
        fell = (tilt_deg > self.skill.fall_tilt_deg) or (trunk_pos[2] < self.skill.min_trunk_z)
        terminated = bool(fell and self.skill.terminate_on_fall)
        if terminated:
            reward -= 2.0
        truncated = self._step_count >= self._max_steps

        obs = self._compute_obs(add_noise=True)
        info = {
            "sim_time": sim_time,
            "trunk_z": float(trunk_pos[2]),
            "tilt_deg": tilt_deg,
            "lin_vel_body": lin_vel_body.tolist(),
            "ang_vel_body": ang_vel_body.tolist(),
            "twist_cmd": self._twist_cmd.tolist(),
            "peak_torque_nm": peak_torque,
            "impact_accel_z": peak_impact_az,
            "foot_contacts": foot_contacts.tolist(),
            "vin_eff": self.bam.vin_eff if self.bam is not None else 7.4,
            "fell": fell,
            "nan_detected": False,
            "reward_terms": breakdown,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = self._trunk_body_id
        cam.distance = 0.72
        cam.elevation = -18.0
        cam.azimuth = 135.0
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
