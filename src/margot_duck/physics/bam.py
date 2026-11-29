"""Exact CPU-MuJoCo BAM M6 XL330 actuator model with backlash encoder feedback.

Reproduces `FrictionDRBamActuator` and `BacklashEncoderBamActuator` from
`pollen-robotics/microduck_rl` (Rhoban `better-actuator-models` v1.0.1 xl330/m6)
directly on native CPU MuJoCo with zero external `bam` or `zmq` build issues.

Physics modeled at every 200 Hz substep:
  1. Dynamixel XL330 firmware P-loop (`kp_fw = 200.0`) -> PWM duty cycle
  2. Optional firmware current clamp (`max_current`: None in upstream training,
     1.75 A XL330 hardware limit, or 1.0 A under robotd impact_guard)
  3. Back-EMF & DC motor electrical torque (`kt * V / R - kt^2 * dq / R`)
  4. Supply voltage `vin` (6.5-8.2 V) with load-dependent sag
     `V_eff = max(vin_min, vin - vin_drop_gain * sum(|tau|))`
  5. M6 gearbox friction budget (Coulomb + Stribeck + linear/quadratic load-dependent
     motor & external friction + viscous damping) scaled by per-env `friction_scale`
  6. Command transport lag via DelayBuffer (3-6 physics steps = 15-30 ms)
  7. Encoder-through-backlash feedback when `passive_<joint>_backlash` hinges exist:
     firmware PD & actor observations read `qpos[servo] + qpos[backlash]`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from margot_duck.contract import (
    DEFAULT_POSE,
    JOINT_NAMES,
    NUM_JOINTS,
    PHYSICS_DT,
    ModelVariant,
    resolve_model_xml,
)

# ---------------------------------------------------------------------------
# Official Rhoban BAM xl330/m6 constants (better-actuator-models 1.0.1)
# ---------------------------------------------------------------------------

XL330_M6_PARAMS: dict[str, float] = {
    "kt": 0.36601349688984386,
    "R": 2.8113923539223227,
    "armature": 0.0018077432831600838,
    "friction_base": 0.004771183165566,
    "friction_stribeck": 0.004676345799486616,
    "load_friction_motor": 0.2667860954283698,
    "load_friction_external": 8.515871897059342e-06,
    "load_friction_motor_stribeck": 1.0722918395099123e-05,
    "load_friction_external_stribeck": 0.08077928978935671,
    "load_friction_motor_quad": 0.009972471242139415,
    "load_friction_external_quad": 0.004902565732332559,
    "dtheta_stribeck": 2.890372094130307,
    "alpha": 8.683259907618984,
    "friction_viscous": 0.005359668274599504,
}

XL330_ENCODER_COUNTS_PER_REV = 4096.0
XL330_KP_DIVISOR = 256.0
XL330_PWM_LIMIT = 885.0
XL330_ERROR_GAIN = (XL330_ENCODER_COUNTS_PER_REV / (2.0 * math.pi)) / (
    XL330_KP_DIVISOR * XL330_PWM_LIMIT
)
XL330_MAX_PWM = 1.0
XL330_MAX_CURRENT = 1.75  # A (XL330-M288 firmware limit)
XL330_IMPACT_GUARD_CURRENT = 1.0  # A (robotd impact_guard limit)
XL330_MAX_TORQUE = XL330_M6_PARAMS["kt"] * XL330_MAX_CURRENT  # 0.6405 Nm

# Stiff frictionloss constraint matching bam.mjlab.BamActuator (no noslip solver)
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)

try:
    from numba import njit as _njit
except ImportError:
    _njit = None


if _njit is not None:

    @_njit(cache=True)
    def _bam_substep_numba(
        q_enc: np.ndarray,
        dq_rotor: np.ndarray,
        q_target: np.ndarray,
        vin: float,
        kt: float,
        kt2: float,
        R: float,
        kp_fw: float,
        error_gain: float,
        has_imax: bool,
        max_current: float,
        max_pwm: float,
        qfrc_constraint: np.ndarray,
        qfrc_bias: np.ndarray,
        efc_type: np.ndarray,
        efc_id: np.ndarray,
        efc_force: np.ndarray,
        nefc: int,
        fric_type: int,
        dof_slot: np.ndarray,
        stribeck: np.ndarray,
        fbase: float,
        fstrib: float,
        lfe: float,
        lfm: float,
        lfes: float,
        lfms: float,
        lfeq: float,
        lfmq: float,
        friction_scale: float,
        force_limit: float,
        fvisc: float,
        motor_out: np.ndarray,
        applied_io: np.ndarray,
        fl_scratch: np.ndarray,
        dof_frictionloss: np.ndarray,
        dof_damping: np.ndarray,
        qfrc_applied: np.ndarray,
        dof_ids: np.ndarray,
    ) -> None:
        n_j = q_enc.shape[0]
        for i in range(n_j):
            duty = (q_target[i] - q_enc[i]) * kp_fw * error_gain
            if has_imax:
                duty_center = (kt * dq_rotor[i]) / vin
                duty_span = (R * max_current) / vin
                lo = duty_center - duty_span
                hi = duty_center + duty_span
                if duty < lo:
                    duty = lo
                elif duty > hi:
                    duty = hi
            if duty < -max_pwm:
                duty = -max_pwm
            elif duty > max_pwm:
                duty = max_pwm
            volts = vin * duty
            motor_out[i] = kt * volts / R - kt2 * dq_rotor[i] / R

        for i in range(n_j):
            fl_scratch[i] = 0.0
        for k in range(nefc):
            if efc_type[k] == fric_type:
                s = dof_slot[efc_id[k]]
                if s >= 0:
                    fl_scratch[s] += efc_force[k]

        for i in range(n_j):
            d = dof_ids[i]
            ext = (qfrc_constraint[d] - qfrc_bias[d]) - fl_scratch[i]
            s = stribeck[i]
            mot = applied_io[i]
            budget = fbase + s * fstrib
            budget += abs(ext * lfe - mot * lfm)
            budget += s * abs(ext * lfes - mot * lfms)
            abs_ext = abs(ext)
            abs_mot = abs(mot)
            if abs_mot > abs_ext:
                quad = lfeq * abs_ext * abs_ext
            else:
                quad = lfmq * abs_mot * abs_mot
            budget += s * quad
            fl_val = budget * friction_scale
            dof_frictionloss[d] = fl_val
            dof_damping[d] = fvisc
            t = motor_out[i]
            if t < -force_limit:
                t = -force_limit
            elif t > force_limit:
                t = force_limit
            applied_io[i] = t
            qfrc_applied[d] = t
else:
    _bam_substep_numba = None


def load_bam_params() -> tuple[dict[str, float], str]:
    """Load XL330 M6 parameters (from `bam` package if installed, else verified table)."""
    try:
        from bam.model import _resolve_json_path  # type: ignore[import-not-found]

        with open(_resolve_json_path(None, "xl330", "m6")) as fh:
            data = json.load(fh)
        return {k: float(data[k]) for k in XL330_M6_PARAMS}, "bam-package"
    except Exception:
        return dict(XL330_M6_PARAMS), "builtin-xl330-m6"


@dataclass
class BamActuatorConfig:
    """Configuration matching upstream `_BAM_ACTUATOR_KWARGS` in microduck_constants.py."""

    kp_fw: float = 200.0
    vin: float = 7.4
    vin_range: tuple[float, float] = (6.5, 8.2)
    vin_drop_gain: float = 0.1
    vin_drop_gain_range: tuple[float, float] = (0.0, 0.2)
    vin_min: float = 6.0
    max_current: float | None = XL330_MAX_CURRENT
    friction_scale: float = 1.0
    friction_scale_range: tuple[float, float] = (0.9, 1.1)
    delay_min_lag: int = 3
    delay_max_lag: int = 6


class DelayBuffer:
    """Ring buffer serving position targets from `lag` physics steps ago."""

    def __init__(self, dim: int, min_lag: int = 3, max_lag: int = 6) -> None:
        if min_lag < 0 or max_lag < min_lag:
            raise ValueError(f"Invalid delay bounds: min_lag={min_lag}, max_lag={max_lag}")
        self.dim = dim
        self.min_lag = min_lag
        self.max_lag = max_lag
        self._cap = max_lag + 1
        self._buf = np.zeros((self._cap, dim), dtype=np.float64)
        self._head = 0
        self._filled = 0

    def reset(self, initial: np.ndarray | None = None) -> None:
        if initial is None:
            self._buf.fill(0.0)
        else:
            self._buf[:] = initial
        self._head = 0
        self._filled = 1

    def push_and_read(self, target: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        self._head = (self._head + 1) % self._cap
        self._buf[self._head] = target
        self._filled = min(self._filled + 1, self._cap)
        if self.max_lag == 0:
            return target
        if self.min_lag == self.max_lag:
            lag = self.min_lag
        elif rng is not None:
            lag = int(rng.integers(self.min_lag, self.max_lag + 1))
        else:
            lag = self.min_lag
        lag = min(lag, self._filled - 1)
        idx = (self._head - lag) % self._cap
        return self._buf[idx]


class BamM6Controller:
    """Per-instance BAM M6 XL330 actuator controller attached to a MuJoCo (model, data)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        cfg: BamActuatorConfig | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg or BamActuatorConfig()
        self.params, self.param_source = load_bam_params()

        # Resolve the 14 servo joints in canonical MicroDuck contract order
        self.joint_ids = np.zeros(NUM_JOINTS, dtype=np.int32)
        self.qpos_ids = np.zeros(NUM_JOINTS, dtype=np.int32)
        self.dof_ids = np.zeros(NUM_JOINTS, dtype=np.int32)
        self.backlash_qpos_ids = np.full(NUM_JOINTS, -1, dtype=np.int32)
        self.backlash_dof_ids = np.full(NUM_JOINTS, -1, dtype=np.int32)

        for i, jname in enumerate(JOINT_NAMES):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"Joint '{jname}' not found in MuJoCo model")
            self.joint_ids[i] = jid
            self.qpos_ids[i] = model.jnt_qposadr[jid]
            self.dof_ids[i] = model.jnt_dofadr[jid]

            bl_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{jname}_backlash"
            )
            if bl_id >= 0:
                self.backlash_qpos_ids[i] = model.jnt_qposadr[bl_id]
                self.backlash_dof_ids[i] = model.jnt_dofadr[bl_id]

        self.has_backlash = bool(np.any(self.backlash_qpos_ids >= 0))
        self._bl_mask = self.backlash_qpos_ids >= 0
        self._bl_safe_qpos = np.where(self._bl_mask, self.backlash_qpos_ids, 0)
        self._bl_safe_dof = np.where(self._bl_mask, self.backlash_dof_ids, 0)

        # Map global dof index -> slot [0..13] or -1 for fast efc friction extraction
        self._dof_slot = np.full(model.nv, -1, dtype=np.int32)
        for i, d in enumerate(self.dof_ids):
            self._dof_slot[d] = i
        self._fric_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)

        # Configure model armature & stiff friction constraints on the 14 servo DOFs
        armature = self.params["armature"]
        for d in self.dof_ids:
            model.dof_armature[d] = armature
            model.dof_damping[d] = 0.0
            model.dof_frictionloss[d] = 0.0
            model.dof_solref[d] = STIFF_SOLREF_FRICTION
            model.dof_solimp[d] = STIFF_SOLIMP_FRICTION

        # Disable XML position actuators (we drive torques directly via qfrc_applied)
        if model.nu > 0:
            model.actuator_gainprm[:, :] = 0.0
            model.actuator_biasprm[:, :] = 0.0

        # Runtime state & scratch buffers
        self.vin = float(self.cfg.vin)
        self.vin_eff = float(self.cfg.vin)
        self.vin_drop_gain = float(self.cfg.vin_drop_gain)
        self.friction_scale = float(self.cfg.friction_scale)
        self.kp_fw = float(self.cfg.kp_fw)
        self.max_current = self.cfg.max_current
        self.delay = DelayBuffer(NUM_JOINTS, self.cfg.delay_min_lag, self.cfg.delay_max_lag)

        self._motor_torque = np.zeros(NUM_JOINTS, dtype=np.float64)
        self.applied_torque = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._fl_scratch = np.zeros(NUM_JOINTS, dtype=np.float64)

    def reset(
        self,
        initial_target: np.ndarray | None = None,
        vin: float | None = None,
        vin_drop_gain: float | None = None,
        friction_scale: float | None = None,
    ) -> None:
        if vin is not None:
            self.vin = float(vin)
        if vin_drop_gain is not None:
            self.vin_drop_gain = float(vin_drop_gain)
        if friction_scale is not None:
            self.friction_scale = float(friction_scale)
        self.vin_eff = self.vin
        self._motor_torque.fill(0.0)
        self.applied_torque.fill(0.0)
        self.data.qfrc_applied[self.dof_ids] = 0.0
        self.delay.reset(
            DEFAULT_POSE.astype(np.float64)
            if initial_target is None
            else np.asarray(initial_target, dtype=np.float64)
        )

    def read_encoder_pos(self) -> np.ndarray:
        """Read 14 joint positions as seen by the magnetic output encoders (through backlash)."""
        q = self.data.qpos[self.qpos_ids].copy()
        if self.has_backlash:
            q[self._bl_mask] += self.data.qpos[self._bl_safe_qpos[self._bl_mask]]
        return q

    def read_encoder_vel(self) -> np.ndarray:
        """Read 14 joint velocities as seen by the output encoders (through backlash)."""
        dq = self.data.qvel[self.dof_ids].copy()
        if self.has_backlash:
            dq[self._bl_mask] += self.data.qvel[self._bl_safe_dof[self._bl_mask]]
        return dq

    def apply_substep(
        self, target_pos: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Compute BAM M6 torque + load-dependent friction and write to MuJoCo data."""
        q_target = self.delay.push_and_read(np.asarray(target_pos, dtype=np.float64), rng=rng)
        q_enc = self.read_encoder_pos()
        dq_rotor = self.data.qvel[self.dof_ids]

        # Battery voltage sag from previous substep's total torque draw
        v_drop = self.vin_drop_gain * float(np.sum(np.abs(self.applied_torque)))
        self.vin_eff = max(self.cfg.vin_min, self.vin - v_drop)

        kt = self.params["kt"]
        R = self.params["R"]
        force_limit = self.vin_eff * kt / R
        has_imax = self.max_current is not None and self.max_current > 0.0
        imax = float(self.max_current) if has_imax else 0.0

        # Stribeck velocity factor stays in NumPy for exact libm behavior
        ratio = np.abs(dq_rotor) / self.params["dtheta_stribeck"]
        stribeck = np.exp(-np.power(ratio, self.params["alpha"]))

        if _bam_substep_numba is not None:
            _bam_substep_numba(
                q_enc,
                dq_rotor,
                q_target,
                self.vin_eff,
                kt,
                kt * kt,
                R,
                self.kp_fw,
                XL330_ERROR_GAIN,
                has_imax,
                imax,
                XL330_MAX_PWM,
                self.data.qfrc_constraint,
                self.data.qfrc_bias,
                self.data.efc_type,
                self.data.efc_id,
                self.data.efc_force,
                int(self.data.nefc),
                self._fric_type,
                self._dof_slot,
                stribeck,
                self.params["friction_base"],
                self.params["friction_stribeck"],
                self.params["load_friction_external"],
                self.params["load_friction_motor"],
                self.params["load_friction_external_stribeck"],
                self.params["load_friction_motor_stribeck"],
                self.params["load_friction_external_quad"],
                self.params["load_friction_motor_quad"],
                self.friction_scale,
                force_limit,
                self.params["friction_viscous"],
                self._motor_torque,
                self.applied_torque,
                self._fl_scratch,
                self.model.dof_frictionloss,
                self.model.dof_damping,
                self.data.qfrc_applied,
                self.dof_ids,
            )
            return self.applied_torque

        # Pure NumPy path (mathematically identical)
        duty = (q_target - q_enc) * self.kp_fw * XL330_ERROR_GAIN
        if has_imax:
            duty_center = (kt * dq_rotor) / self.vin_eff
            duty_span = (R * imax) / self.vin_eff
            duty = np.clip(duty, duty_center - duty_span, duty_center + duty_span)
        duty = np.clip(duty, -XL330_MAX_PWM, XL330_MAX_PWM)
        volts = self.vin_eff * duty
        motor = kt * volts / R - (kt * kt) * dq_rotor / R

        # Extract MuJoCo's own dof-friction constraint force so we don't double-count it
        own_fric = np.zeros(NUM_JOINTS, dtype=np.float64)
        nefc = int(self.data.nefc)
        if nefc > 0:
            types = self.data.efc_type[:nefc]
            mask = types == self._fric_type
            if np.any(mask):
                ids = self.data.efc_id[:nefc][mask]
                forces = self.data.efc_force[:nefc][mask]
                slots = self._dof_slot[ids]
                valid = slots >= 0
                if np.any(valid):
                    np.add.at(own_fric, slots[valid], forces[valid])

        ext = (
            self.data.qfrc_constraint[self.dof_ids] - self.data.qfrc_bias[self.dof_ids]
        ) - own_fric
        mot = self.applied_torque

        budget = (
            self.params["friction_base"]
            + stribeck * self.params["friction_stribeck"]
            + np.abs(
                ext * self.params["load_friction_external"]
                - mot * self.params["load_friction_motor"]
            )
            + stribeck
            * np.abs(
                ext * self.params["load_friction_external_stribeck"]
                - mot * self.params["load_friction_motor_stribeck"]
            )
        )
        abs_ext = np.abs(ext)
        abs_mot = np.abs(mot)
        quad = np.where(
            abs_mot > abs_ext,
            self.params["load_friction_external_quad"] * (abs_ext**2),
            self.params["load_friction_motor_quad"] * (abs_mot**2),
        )
        fl = (budget + stribeck * quad) * self.friction_scale

        self.model.dof_frictionloss[self.dof_ids] = fl
        self.model.dof_damping[self.dof_ids] = self.params["friction_viscous"]
        applied = np.clip(motor, -force_limit, force_limit)
        self._motor_torque[:] = motor
        self.applied_torque[:] = applied
        self.data.qfrc_applied[self.dof_ids] = applied
        return self.applied_torque


def _ensure_floor_scene(xml_path: Path) -> mujoco.MjModel:
    """Load an MJCF; if it's a bare robot_*.xml (no floor geom), wrap with a clean arena floor."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    has_floor = any(
        g.type == mujoco.mjtGeom.mjGEOM_PLANE or g.name == "floor" for g in spec.geoms
    )
    if not has_floor:
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [0.0, 0.0, 0.05]
        floor.rgba = [0.85, 0.87, 0.90, 1.0]
        floor.friction = [1.0, 0.005, 0.0001]
        floor.condim = 3
        light = spec.worldbody.add_light()
        light.pos = [0.0, 0.0, 3.0]
        light.dir = [0.0, 0.0, -1.0]
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    return model


def load_microduck_model(
    variant: ModelVariant = "walk",
    bam_cfg: BamActuatorConfig | None = None,
    use_bam: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData, BamM6Controller | None]:
    """Load a MicroDuck MJCF model variant and attach the BAM M6 actuator controller."""
    xml_path = resolve_model_xml(variant)
    model = _ensure_floor_scene(xml_path)
    data = mujoco.MjData(model)
    bam = BamM6Controller(model, data, cfg=bam_cfg) if use_bam else None
    return model, data, bam
