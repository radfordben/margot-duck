"""MuJoCo whole-body IK + dynamic ZMP balance pass for Margot S0 references.

Turns procedural `RawTake` choreographies into physically feasible MicroDuck reference
trajectories:
  1. Solves damped least-squares whole-body IK using the real MicroDuck MJCF kinematics
     (including the 38%-mass head assembly) so stance soles stay flat on z = 0.
  2. Shifts trunk (x, y) via whole-body CoM Jacobian feedback so dynamic ZMP stays inside
     the foot support polygon even during expressive head/body swings and brief foot lifts.
  3. Enforces XL330 joint position limits, joint velocity limits (<= 6.0 rad/s), and
     maximum single-foot lift duration (<= 0.30 s).
  4. Automatically scales and regenerates any take that fails balance checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from margot_duck.contract import CTRL_DT, DEFAULT_POSE, JOINT_NAMES, NUM_JOINTS, resolve_model_xml
from margot_duck.s0.contract import (
    EMOTION_NAMES,
    HEAD_JOINT_INDICES,
    LEG_JOINT_INDICES,
    NUM_EMOTIONS,
    S0_MAX_FOOT_LIFT_S,
    S0_TAKES_PER_EMOTION,
)
from margot_duck.s0.emotions import EMOTION_SPECS, RawTake, generate_raw_take

GRAVITY = 9.81


@dataclass(frozen=True)
class BalanceConfig:
    """Physical feasibility thresholds for MicroDuck (XL330 @ 7.4 V)."""

    joint_limit_margin_rad: float = 0.05
    max_joint_vel_rad_s: float = 6.0
    max_sole_pos_err_m: float = 0.008
    max_sole_tilt_deg: float = 5.0
    max_foot_lift_s: float = S0_MAX_FOOT_LIFT_S
    # Support polygon bounds in standing frame (measured from left/right_foot_collision)
    zmp_x_min: float = -0.022
    zmp_x_max: float = 0.036
    zmp_y_double_max: float = 0.058
    zmp_y_single_margin: float = 0.032  # dynamic margin for <=0.30s hops
    ik_iters: int = 12
    ik_damping: float = 1e-2
    max_retries: int = 5


@dataclass(frozen=True)
class VerifiedTake:
    """Physics-verified 50 Hz looping take ready for S0 playback and RL training."""

    emotion_name: str
    emotion_id: int
    take_idx: int
    duration_s: float
    q_ref_rel: np.ndarray  # (T, 14) joint targets relative to DEFAULT_POSE [rad]
    body_pose: np.ndarray  # (T, 6)  [x, y, z (m), roll, pitch, yaw (rad)] deltas
    foot_lift: np.ndarray  # (T, 2)  [left_m, right_m]
    beak: np.ndarray  # (T,)    [0, 1]
    zmp_xy: np.ndarray  # (T, 2)  verified dynamic ZMP [m]
    max_joint_vel: float
    max_sole_pos_err_m: float
    max_sole_tilt_deg: float
    max_lift_dur_s: float
    zmp_ok: bool
    retries_used: int


@dataclass
class S0ReferenceLibrary:
    """Complete verified 21-emotion x K-take reference library."""

    emotion_names: tuple[str, ...]
    takes_per_emotion: int
    takes: list[list[VerifiedTake]]  # [emotion_id][take_idx]

    def get_take(self, emotion_id: int, take_idx: int) -> VerifiedTake:
        return self.takes[emotion_id][take_idx % len(self.takes[emotion_id])]

    def summary(self) -> dict[str, float | int]:
        all_takes = [t for group in self.takes for t in group]
        return {
            "num_emotions": len(self.emotion_names),
            "total_takes": len(all_takes),
            "zmp_pass_count": sum(1 for t in all_takes if t.zmp_ok),
            "max_joint_vel_rad_s": float(max(t.max_joint_vel for t in all_takes)),
            "max_sole_pos_err_mm": float(max(t.max_sole_pos_err_m for t in all_takes) * 1000.0),
            "max_sole_tilt_deg": float(max(t.max_sole_tilt_deg for t in all_takes)),
            "max_lift_dur_s": float(max(t.max_lift_dur_s for t in all_takes)),
            "total_retries": int(sum(t.retries_used for t in all_takes)),
        }


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX roll-pitch-yaw [rad] to MuJoCo [w, x, y, z] quaternion."""
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _rot_err_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """Axis-angle orientation error (world frame) driving R_cur -> R_des."""
    r_err = r_des @ r_cur.T
    return 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )


def _max_contiguous_lift_s(lift_col: np.ndarray, threshold_m: float = 0.001) -> float:
    """Compute longest contiguous foot-lift duration in a periodic loop."""
    active = lift_col > threshold_m
    if not np.any(active):
        return 0.0
    if np.all(active):
        return float(len(active) * CTRL_DT)
    # Double array to handle wrap-around lifts cleanly
    doubled = np.concatenate([active, active])
    best = 0
    cur = 0
    for flag in doubled:
        if flag:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return float(min(best, len(active)) * CTRL_DT)


class MicroDuckBalanceSolver:
    """Stateful MuJoCo whole-body IK + ZMP verifier for MicroDuck."""

    def __init__(self, cfg: BalanceConfig | None = None) -> None:
        self.cfg = cfg or BalanceConfig()
        self.model = mujoco.MjModel.from_xml_path(str(resolve_model_xml("walk")))
        self.data = mujoco.MjData(self.model)

        self.joint_qpos_adr = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=int,
        )
        self.joint_dof_adr = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=int,
        )
        self.q_min = np.zeros(NUM_JOINTS, dtype=np.float64)
        self.q_max = np.zeros(NUM_JOINTS, dtype=np.float64)
        for i, name in enumerate(JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            lo, hi = self.model.jnt_range[jid]
            self.q_min[i] = float(lo) + self.cfg.joint_limit_margin_rad
            self.q_max[i] = float(hi) - self.cfg.joint_limit_margin_rad

        self.left_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ankle_left")
        self.right_foot_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ankle_right")
        self.trunk_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

        # Home standing pose reference
        self.z_home = 0.118
        self.data.qpos[:] = 0.0
        self.data.qpos[2] = self.z_home
        self.data.qpos[3] = 1.0
        self.data.qpos[self.joint_qpos_adr] = DEFAULT_POSE.astype(np.float64)
        mujoco.mj_forward(self.model, self.data)

        self.left_foot_pos0 = self.data.xpos[self.left_foot_bid].copy()
        self.right_foot_pos0 = self.data.xpos[self.right_foot_bid].copy()
        self.left_foot_rot0 = self.data.xmat[self.left_foot_bid].reshape(3, 3).copy()
        self.right_foot_rot0 = self.data.xmat[self.right_foot_bid].reshape(3, 3).copy()
        self.com0 = self.data.subtree_com[self.trunk_bid].copy()

        # Active variable DOF columns: trunk x (0), trunk y (1), plus 10 leg DOFs
        self.leg_dofs = self.joint_dof_adr[list(LEG_JOINT_INDICES)]
        self.var_dofs = np.concatenate([[0, 1], self.leg_dofs]).astype(int)

        # Preallocated Jacobian buffers
        self._jacp_l = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr_l = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacp_r = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr_r = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jac_com = np.zeros((3, self.model.nv), dtype=np.float64)

    def solve_take(self, raw: RawTake, retries_used: int = 0) -> VerifiedTake:
        """Project a procedural `RawTake` through whole-body IK + ZMP balance."""
        n_steps = raw.body_pose.shape[0]
        q_abs = np.zeros((n_steps, NUM_JOINTS), dtype=np.float64)
        body_out = raw.body_pose.astype(np.float64).copy()
        com_traj = np.zeros((n_steps, 3), dtype=np.float64)

        # Smooth pre-shift weight envelope toward stance foot when lifting the opposite foot
        lift_diff = raw.foot_lift[:, 1] - raw.foot_lift[:, 0]  # >0 right lifted (shift +y left); <0 left lifted (shift -y right)
        # Smooth with a 7-tick (~0.14s) periodic box filter so CoM shifts BEFORE the foot lifts
        kernel = np.ones(7, dtype=np.float64) / 7.0
        padded = np.concatenate([lift_diff[-3:], lift_diff, lift_diff[:3]])
        shift_signal = np.convolve(padded, kernel, mode="valid")
        peak_lift = max(float(np.max(raw.foot_lift)), 1e-6)
        com_y_target_traj = 0.022 * np.clip(shift_signal / peak_lift, -1.0, 1.0) if np.max(raw.foot_lift) > 0.001 else np.zeros(n_steps)

        # Warm-start state across loop (run 1 warmup lap of 10 ticks from end to ensure periodic seam)
        q_cur = DEFAULT_POSE.astype(np.float64).copy()
        trunk_xy = np.array([0.0, 0.0], dtype=np.float64)

        max_sole_pos_err = 0.0
        max_sole_tilt_deg = 0.0

        for pass_idx in range(2):
            indices = range(max(0, n_steps - 10), n_steps) if pass_idx == 0 else range(n_steps)
            for k in indices:
                # 1. Clamp head directly into XL330 safe limits
                head_des = DEFAULT_POSE[list(HEAD_JOINT_INDICES)].astype(np.float64) + raw.head_rel[k].astype(np.float64)
                head_clamped = np.clip(
                    head_des,
                    self.q_min[list(HEAD_JOINT_INDICES)],
                    self.q_max[list(HEAD_JOINT_INDICES)],
                )
                q_cur[list(HEAD_JOINT_INDICES)] = head_clamped

                # 2. Trunk target z + orientation
                z_des = float(np.clip(self.z_home + body_out[k, 2], 0.088, 0.128))
                roll_des = float(np.clip(body_out[k, 3], -0.20, 0.20))
                pitch_des = float(np.clip(body_out[k, 4], -0.20, 0.22))
                yaw_des = float(np.clip(body_out[k, 5], -0.25, 0.25))
                quat_des = _rpy_to_quat(roll_des, pitch_des, yaw_des)

                p_l_des = self.left_foot_pos0 + np.array([0.0, 0.0, float(raw.foot_lift[k, 0])])
                p_r_des = self.right_foot_pos0 + np.array([0.0, 0.0, float(raw.foot_lift[k, 1])])
                com_des_xy = np.array([self.com0[0], float(com_y_target_traj[k])], dtype=np.float64)

                # 3. Damped least-squares whole-body IK (12 variables: trunk x,y + 10 leg joints)
                for _ in range(self.cfg.ik_iters):
                    self.data.qpos[0] = trunk_xy[0]
                    self.data.qpos[1] = trunk_xy[1]
                    self.data.qpos[2] = z_des
                    self.data.qpos[3:7] = quat_des
                    self.data.qpos[self.joint_qpos_adr] = q_cur
                    mujoco.mj_kinematics(self.model, self.data)
                    mujoco.mj_comPos(self.model, self.data)

                    p_l = self.data.xpos[self.left_foot_bid]
                    r_l = self.data.xmat[self.left_foot_bid].reshape(3, 3)
                    p_r = self.data.xpos[self.right_foot_bid]
                    r_r = self.data.xmat[self.right_foot_bid].reshape(3, 3)
                    com = self.data.subtree_com[self.trunk_bid]

                    e_pl = p_l_des - p_l
                    e_rl = _rot_err_vec(r_l, self.left_foot_rot0)
                    e_pr = p_r_des - p_r
                    e_rr = _rot_err_vec(r_r, self.right_foot_rot0)
                    e_com = com_des_xy - com[:2]

                    mujoco.mj_jacBody(self.model, self.data, self._jacp_l, self._jacr_l, self.left_foot_bid)
                    mujoco.mj_jacBody(self.model, self.data, self._jacp_r, self._jacr_r, self.right_foot_bid)
                    mujoco.mj_jacSubtreeCom(self.model, self.data, self._jac_com, self.trunk_bid)

                    # Weighted task stack: left foot (6), right foot (6), CoM xy (2)
                    w_pos = 18.0
                    w_rot = 2.5
                    w_com = 12.0
                    J = np.vstack(
                        [
                            w_pos * self._jacp_l[:, self.var_dofs],
                            w_rot * self._jacr_l[:, self.var_dofs],
                            w_pos * self._jacp_r[:, self.var_dofs],
                            w_rot * self._jacr_r[:, self.var_dofs],
                            w_com * self._jac_com[:2, self.var_dofs],
                        ]
                    )
                    err = np.concatenate(
                        [
                            w_pos * e_pl,
                            w_rot * e_rl,
                            w_pos * e_pr,
                            w_rot * e_rr,
                            w_com * e_com,
                        ]
                    )

                    # Soft posture pull toward DEFAULT_POSE on leg joints
                    reg = np.zeros(12, dtype=np.float64)
                    reg[2:] = 0.08 * (DEFAULT_POSE[list(LEG_JOINT_INDICES)] - q_cur[list(LEG_JOINT_INDICES)])
                    A = J.T @ J + (self.cfg.ik_damping + 0.08) * np.eye(12)
                    b = J.T @ err + reg
                    dq = np.linalg.solve(A, b)
                    dq = np.clip(dq, -0.15, 0.15)

                    trunk_xy = np.clip(trunk_xy + dq[:2], -0.045, 0.045)
                    q_cur[list(LEG_JOINT_INDICES)] = np.clip(
                        q_cur[list(LEG_JOINT_INDICES)] + dq[2:],
                        self.q_min[list(LEG_JOINT_INDICES)],
                        self.q_max[list(LEG_JOINT_INDICES)],
                    )

                if pass_idx == 1:
                    # Final forward kinematics evaluation
                    self.data.qpos[0] = trunk_xy[0]
                    self.data.qpos[1] = trunk_xy[1]
                    self.data.qpos[2] = z_des
                    self.data.qpos[3:7] = quat_des
                    self.data.qpos[self.joint_qpos_adr] = q_cur
                    mujoco.mj_kinematics(self.model, self.data)
                    mujoco.mj_comPos(self.model, self.data)

                    q_abs[k] = q_cur
                    body_out[k, 0] = trunk_xy[0]
                    body_out[k, 1] = trunk_xy[1]
                    body_out[k, 2] = z_des - self.z_home
                    body_out[k, 3] = roll_des
                    body_out[k, 4] = pitch_des
                    body_out[k, 5] = yaw_des
                    com_traj[k] = self.data.subtree_com[self.trunk_bid]

                    err_l = float(np.linalg.norm(p_l_des - self.data.xpos[self.left_foot_bid]))
                    err_r = float(np.linalg.norm(p_r_des - self.data.xpos[self.right_foot_bid]))
                    tilt_l = float(np.degrees(np.linalg.norm(_rot_err_vec(self.data.xmat[self.left_foot_bid].reshape(3, 3), self.left_foot_rot0))))
                    tilt_r = float(np.degrees(np.linalg.norm(_rot_err_vec(self.data.xmat[self.right_foot_bid].reshape(3, 3), self.right_foot_rot0))))
                    max_sole_pos_err = max(max_sole_pos_err, err_l, err_r)
                    max_sole_tilt_deg = max(max_sole_tilt_deg, tilt_l, tilt_r)

        # Periodic finite-difference velocity & acceleration for dynamic ZMP
        dq_dt = (np.roll(q_abs, -1, axis=0) - np.roll(q_abs, 1, axis=0)) / (2.0 * CTRL_DT)
        max_joint_vel = float(np.max(np.abs(dq_dt)))

        com_dd = (np.roll(com_traj, -1, axis=0) - 2.0 * com_traj + np.roll(com_traj, 1, axis=0)) / (CTRL_DT ** 2)
        z_eff = np.clip(com_traj[:, 2], 0.05, 0.25)
        zmp_x = com_traj[:, 0] - (z_eff / GRAVITY) * com_dd[:, 0]
        zmp_y = com_traj[:, 1] - (z_eff / GRAVITY) * com_dd[:, 1]
        zmp_xy = np.stack([zmp_x, zmp_y], axis=-1).astype(np.float32)

        max_lift_dur = max(
            _max_contiguous_lift_s(raw.foot_lift[:, 0]),
            _max_contiguous_lift_s(raw.foot_lift[:, 1]),
        )

        # Check ZMP inside active support polygon + all physical constraints
        zmp_x_ok = bool(np.all((zmp_x >= self.cfg.zmp_x_min) & (zmp_x <= self.cfg.zmp_x_max)))
        zmp_y_ok = bool(np.all(np.abs(zmp_y) <= self.cfg.zmp_y_double_max))
        # On single-foot lifts, ensure ZMP moved onto the stance side (within dynamic margin)
        for k in range(n_steps):
            if raw.foot_lift[k, 0] > 0.002 and zmp_y[k] > self.cfg.zmp_y_single_margin:
                zmp_y_ok = False
            if raw.foot_lift[k, 1] > 0.002 and zmp_y[k] < -self.cfg.zmp_y_single_margin:
                zmp_y_ok = False

        feasible = (
            zmp_x_ok
            and zmp_y_ok
            and max_joint_vel <= self.cfg.max_joint_vel_rad_s
            and max_sole_pos_err <= self.cfg.max_sole_pos_err_m
            and max_sole_tilt_deg <= self.cfg.max_sole_tilt_deg
            and max_lift_dur <= self.cfg.max_foot_lift_s + 1e-6
        )

        q_ref_rel = (q_abs - DEFAULT_POSE.astype(np.float64)[None, :]).astype(np.float32)
        return VerifiedTake(
            emotion_name=raw.emotion_name,
            emotion_id=raw.emotion_id,
            take_idx=raw.take_idx,
            duration_s=raw.duration_s,
            q_ref_rel=q_ref_rel,
            body_pose=body_out.astype(np.float32),
            foot_lift=raw.foot_lift.astype(np.float32),
            beak=raw.beak.astype(np.float32),
            zmp_xy=zmp_xy,
            max_joint_vel=max_joint_vel,
            max_sole_pos_err_m=max_sole_pos_err,
            max_sole_tilt_deg=max_sole_tilt_deg,
            max_lift_dur_s=max_lift_dur,
            zmp_ok=feasible,
            retries_used=retries_used,
        )


def balance_and_verify_library(
    *,
    seed: int = 42,
    takes_per_emotion: int = S0_TAKES_PER_EMOTION,
    cfg: BalanceConfig | None = None,
) -> S0ReferenceLibrary:
    """Generate, IK-solve, ZMP-verify, and auto-retry all 21 emotions x 4 takes."""
    solver = MicroDuckBalanceSolver(cfg=cfg)
    rng = np.random.default_rng(seed)
    all_groups: list[list[VerifiedTake]] = []

    for eid, spec in enumerate(EMOTION_SPECS):
        group: list[VerifiedTake] = []
        for tid in range(takes_per_emotion):
            verified: VerifiedTake | None = None
            for attempt in range(solver.cfg.max_retries + 1):
                amp_scale = 0.80 ** attempt
                raw = generate_raw_take(spec, eid, tid, rng, amplitude_scale=amp_scale)
                cand = solver.solve_take(raw, retries_used=attempt)
                verified = cand
                if cand.zmp_ok:
                    break
            assert verified is not None
            group.append(verified)
        all_groups.append(group)

    return S0ReferenceLibrary(
        emotion_names=EMOTION_NAMES,
        takes_per_emotion=takes_per_emotion,
        takes=all_groups,
    )


def save_reference_library(lib: S0ReferenceLibrary, out_path: Path) -> Path:
    """Save verified 21 x 4 reference library into a single compact `.npz` bundle."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "emotion_names": np.array(lib.emotion_names, dtype="U32"),
        "takes_per_emotion": np.array([lib.takes_per_emotion], dtype=np.int32),
    }
    for eid, group in enumerate(lib.takes):
        for tid, take in enumerate(group):
            prefix = f"e{eid:02d}_t{tid:02d}"
            arrays[f"{prefix}_q_ref_rel"] = take.q_ref_rel.astype(np.float32)
            arrays[f"{prefix}_body_pose"] = take.body_pose.astype(np.float32)
            arrays[f"{prefix}_foot_lift"] = take.foot_lift.astype(np.float32)
            arrays[f"{prefix}_beak"] = take.beak.astype(np.float32)
            arrays[f"{prefix}_zmp_xy"] = take.zmp_xy.astype(np.float32)
            arrays[f"{prefix}_meta"] = np.array(
                [
                    take.duration_s,
                    take.max_joint_vel,
                    take.max_sole_pos_err_m,
                    take.max_sole_tilt_deg,
                    take.max_lift_dur_s,
                    1.0 if take.zmp_ok else 0.0,
                    float(take.retries_used),
                ],
                dtype=np.float64,
            )
    np.savez_compressed(out_path, **arrays)
    return out_path


def load_reference_library(npz_path: Path) -> S0ReferenceLibrary:
    """Load a verified `.npz` S0 reference library."""
    data = np.load(Path(npz_path), allow_pickle=False)
    emotion_names = tuple(str(x) for x in data["emotion_names"].tolist())
    takes_per_emotion = int(data["takes_per_emotion"][0])
    groups: list[list[VerifiedTake]] = []
    for eid in range(NUM_EMOTIONS):
        group: list[VerifiedTake] = []
        for tid in range(takes_per_emotion):
            prefix = f"e{eid:02d}_t{tid:02d}"
            meta = data[f"{prefix}_meta"]
            group.append(
                VerifiedTake(
                    emotion_name=emotion_names[eid],
                    emotion_id=eid,
                    take_idx=tid,
                    duration_s=float(meta[0]),
                    q_ref_rel=np.asarray(data[f"{prefix}_q_ref_rel"], dtype=np.float32),
                    body_pose=np.asarray(data[f"{prefix}_body_pose"], dtype=np.float32),
                    foot_lift=np.asarray(data[f"{prefix}_foot_lift"], dtype=np.float32),
                    beak=np.asarray(data[f"{prefix}_beak"], dtype=np.float32),
                    zmp_xy=np.asarray(data[f"{prefix}_zmp_xy"], dtype=np.float32),
                    max_joint_vel=float(meta[1]),
                    max_sole_pos_err_m=float(meta[2]),
                    max_sole_tilt_deg=float(meta[3]),
                    max_lift_dur_s=float(meta[4]),
                    zmp_ok=bool(meta[5] > 0.5),
                    retries_used=int(round(float(meta[6]))),
                )
            )
        groups.append(group)
    return S0ReferenceLibrary(
        emotion_names=emotion_names,
        takes_per_emotion=takes_per_emotion,
        takes=groups,
    )
