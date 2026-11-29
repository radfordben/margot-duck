"""Non-accumulating sim-to-real Domain Randomization for MicroDuck.

Mirrors the proven DR recipe from `pollen-robotics/microduck_rl`:
  - Body mass & inertia scaling (±5%, coupled)
  - Trunk & head CoM offsets (±3-8 mm)
  - Foot friction (0.7-1.3)
  - Reflected rotor armature (±10%)
  - BAM battery voltage (6.5-8.2 V), sag gain (0.0-0.2 V/Nm), friction scale (0.9-1.1)
  - IMU mounting misalignment (up to 6° random-axis rotation)
  - Per-joint encoder bias (±0.015 rad)
  - Periodic velocity pushes (±0.3 m/s every 3-6 s)

INVARIANT: Every randomization snapshots compile-time MuJoCo defaults ONCE on
construction and ALWAYS restores before applying a fresh episode sample, so DR
can never accumulate drift across episodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from margot_duck.contract import NUM_JOINTS, euler_rpy_to_quat
from margot_duck.physics.bam import BamM6Controller


@dataclass
class DRConfig:
    """Domain randomization switches and ranges."""

    enabled: bool = True
    mass_scale_range: tuple[float, float] = (0.95, 1.05)
    com_offset_m: float = 0.004  # ±4 mm trunk & head CoM
    foot_friction_range: tuple[float, float] = (0.7, 1.3)
    armature_scale_range: tuple[float, float] = (0.9, 1.1)
    bam_vin_range: tuple[float, float] = (6.5, 8.2)
    bam_vin_drop_gain_range: tuple[float, float] = (0.0, 0.2)
    bam_friction_scale_range: tuple[float, float] = (0.9, 1.1)
    imu_misalignment_deg: float = 6.0
    encoder_bias_rad: float = 0.015
    push_enabled: bool = True
    push_interval_s: tuple[float, float] = (3.0, 6.0)
    push_vel_range: tuple[float, float] = (-0.3, 0.3)
    obs_noise_scale: float = 1.0

    @classmethod
    def disabled(cls) -> DRConfig:
        return cls(enabled=False, push_enabled=False, obs_noise_scale=0.0)

    @classmethod
    def light(cls) -> DRConfig:
        return cls(
            enabled=True,
            mass_scale_range=(0.98, 1.02),
            com_offset_m=0.002,
            foot_friction_range=(0.85, 1.15),
            armature_scale_range=(0.95, 1.05),
            bam_vin_range=(7.0, 7.8),
            bam_vin_drop_gain_range=(0.0, 0.12),
            bam_friction_scale_range=(0.95, 1.05),
            imu_misalignment_deg=3.0,
            encoder_bias_rad=0.008,
            push_enabled=True,
            push_vel_range=(-0.18, 0.18),
            obs_noise_scale=0.5,
        )

    @classmethod
    def sim2real(cls) -> DRConfig:
        return cls()


class DomainRandomizer:
    """Applies non-accumulating per-episode physics, sensor, and push DR."""

    def __init__(
        self,
        model: mujoco.MjModel,
        bam: BamM6Controller | None,
        cfg: DRConfig | None = None,
    ) -> None:
        self.model = model
        self.bam = bam
        self.cfg = cfg or DRConfig()

        # Snapshot pristine compile-time model values (never mutated)
        self._base_mass = model.body_mass.copy()
        self._base_inertia = model.body_inertia.copy()
        self._base_ipos = model.body_ipos.copy()
        self._base_friction = model.geom_friction.copy()
        self._base_armature = model.dof_armature.copy()

        # Locate trunk, head, and foot geoms/bodies
        self._trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self._head_body_ids = [
            bid
            for bid in range(model.nbody)
            if any(
                key in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "")
                for key in ("neck", "head", "jaw")
            )
        ]
        self._foot_geom_ids = [
            gid
            for gid in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "")
            in ("left_foot_collision", "right_foot_collision")
        ]

        # Per-episode sensor perturbation state
        self.imu_offset_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.encoder_bias = np.zeros(NUM_JOINTS, dtype=np.float32)
        self._next_push_time = float("inf")

    def restore_defaults(self) -> None:
        self.model.body_mass[:] = self._base_mass
        self.model.body_inertia[:] = self._base_inertia
        self.model.body_ipos[:] = self._base_ipos
        self.model.geom_friction[:] = self._base_friction
        self.model.dof_armature[:] = self._base_armature
        self.imu_offset_quat[:] = (1.0, 0.0, 0.0, 0.0)
        self.encoder_bias.fill(0.0)

    def randomize_episode(self, rng: np.random.Generator) -> dict[str, float]:
        """Restore compile-time defaults, then sample fresh per-episode DR parameters."""
        self.restore_defaults()
        info: dict[str, float] = {}

        if not self.cfg.enabled:
            self._next_push_time = float("inf")
            if self.bam is not None:
                self.bam.reset()
            return info

        # 1. Coupled mass & inertia scaling across all non-world bodies
        m_lo, m_hi = self.cfg.mass_scale_range
        scales = rng.uniform(m_lo, m_hi, size=self.model.nbody)
        scales[0] = 1.0  # worldbody stays untouched
        self.model.body_mass[:] = self._base_mass * scales
        self.model.body_inertia[:] = self._base_inertia * scales[:, None]
        info["dr_mass_scale_mean"] = float(np.mean(scales[1:])) if len(scales) > 1 else 1.0

        # 2. Trunk & head CoM offsets
        com_r = self.cfg.com_offset_m
        if com_r > 0.0:
            if self._trunk_id >= 0:
                self.model.body_ipos[self._trunk_id] = self._base_ipos[
                    self._trunk_id
                ] + rng.uniform(-com_r, com_r, size=3)
            for bid in self._head_body_ids:
                self.model.body_ipos[bid] = self._base_ipos[bid] + rng.uniform(
                    -com_r, com_r, size=3
                )

        # 3. Foot ground friction
        f_lo, f_hi = self.cfg.foot_friction_range
        foot_mu = float(rng.uniform(f_lo, f_hi))
        for gid in self._foot_geom_ids:
            self.model.geom_friction[gid, 0] = foot_mu
        info["dr_foot_friction"] = foot_mu

        # 4. Rotor armature scaling
        a_lo, a_hi = self.cfg.armature_scale_range
        arm_scale = float(rng.uniform(a_lo, a_hi))
        self.model.dof_armature[:] = self._base_armature * arm_scale
        info["dr_armature_scale"] = arm_scale

        # 5. BAM voltage, sag gain, and friction scale
        if self.bam is not None:
            vin = float(rng.uniform(*self.cfg.bam_vin_range))
            sag = float(rng.uniform(*self.cfg.bam_vin_drop_gain_range))
            fscale = float(rng.uniform(*self.cfg.bam_friction_scale_range))
            self.bam.reset(vin=vin, vin_drop_gain=sag, friction_scale=fscale)
            info["dr_vin"] = vin
            info["dr_vin_drop_gain"] = sag
            info["dr_bam_friction_scale"] = fscale

        # 6. Zero-centered IMU mounting misalignment
        if self.cfg.imu_misalignment_deg > 0.0:
            max_rad = math.radians(self.cfg.imu_misalignment_deg)
            # Sample random unit axis + angle in [0, max_rad]
            axis = rng.normal(size=3)
            norm = float(np.linalg.norm(axis))
            if norm > 1e-8:
                axis /= norm
                angle = float(rng.uniform(0.0, max_rad))
                half = 0.5 * angle
                self.imu_offset_quat[:] = (
                    math.cos(half),
                    axis[0] * math.sin(half),
                    axis[1] * math.sin(half),
                    axis[2] * math.sin(half),
                )
        else:
            self.imu_offset_quat[:] = euler_rpy_to_quat(0.0, 0.0, 0.0)

        # 7. Per-joint encoder zero offset
        if self.cfg.encoder_bias_rad > 0.0:
            self.encoder_bias[:] = rng.uniform(
                -self.cfg.encoder_bias_rad, self.cfg.encoder_bias_rad, size=NUM_JOINTS
            ).astype(np.float32)

        # 8. Schedule first velocity push
        if self.cfg.push_enabled:
            self._next_push_time = float(rng.uniform(*self.cfg.push_interval_s))
        else:
            self._next_push_time = float("inf")

        return info

    def maybe_apply_push(
        self, data: mujoco.MjData, sim_time: float, rng: np.random.Generator
    ) -> np.ndarray | None:
        """Apply a planar velocity impulse when due; returns [dvx, dvy] if pushed."""
        if not self.cfg.push_enabled or sim_time < self._next_push_time:
            return None
        dv = rng.uniform(*self.cfg.push_vel_range, size=2)
        data.qvel[0] += dv[0]
        data.qvel[1] += dv[1]
        self._next_push_time = sim_time + float(rng.uniform(*self.cfg.push_interval_s))
        return dv.astype(np.float32)
