"""Read-only Shadow ONNX Policy Verifier (inspired by microduck-observer).

Feeds live `robot.state` IMU and encoder frames (or CPU MuJoCo telemetry) through
any `61D -> 14D` ONNX policy WITHOUT EVER sending a motion or intent command to
`robotd`. Designed for Day-1 hardware bring-up to catch inverted IMU axes, swapped
servo IDs, wrong zero offsets, or exploding normalizer outputs before energizing
legs on a new trick.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

from margot_duck.contract import (
    ACTION_DIM,
    DEFAULT_POSE,
    OBS_DIM,
    build_observation,
)
from margot_duck.hardware.robotd_client import RobotdClient

DEFAULT_ACTION_SCALE = 1.0

ShadowVerdict = Literal["SAFE_TO_ENABLE", "WARN", "BLOCK"]


@dataclass
class ShadowCheckReport:
    policy_path: str
    source: str
    verdict: ShadowVerdict
    frames_evaluated: int
    write_commands_sent: int
    finite_ok: bool
    gravity_upright_ok: bool
    joint_range_ok: bool
    action_norm_ok: bool
    latency_ok: bool
    mean_gravity_z: float
    mean_action_norm: float
    max_action_norm: float
    max_abs_action: float
    max_joint_delta_rad: float
    p95_latency_ms: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_vec(state: dict[str, Any], keys: tuple[str, ...], length: int, default: np.ndarray) -> np.ndarray:
    for k in keys:
        if k in state and state[k] is not None:
            arr = np.asarray(state[k], dtype=np.float32).reshape(-1)
            if arr.size >= length:
                return arr[:length].copy()
    return default.copy()


def build_obs_from_robot_state(
    state: dict[str, Any],
    last_action: np.ndarray,
    *,
    twist_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a `robot.state` dict into the canonical 61D observation without touching motors.

    Returns `(obs61, projected_gravity, joint_pos)`.
    """
    ang_vel = _extract_vec(
        state,
        ("base_ang_vel", "gyro", "imu_gyro"),
        3,
        np.zeros(3, dtype=np.float32),
    )
    gravity = _extract_vec(
        state,
        ("projected_gravity", "gravity", "imu_gravity"),
        3,
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
    )
    q_meas = _extract_vec(
        state,
        ("joint_pos", "q", "positions"),
        ACTION_DIM,
        DEFAULT_POSE.astype(np.float32),
    )
    dq_meas = _extract_vec(
        state,
        ("joint_vel", "dq", "velocities"),
        ACTION_DIM,
        np.zeros(ACTION_DIM, dtype=np.float32),
    )
    obs61 = build_observation(
        base_ang_vel=ang_vel,
        projected_gravity=gravity,
        joint_pos=q_meas,
        joint_vel=dq_meas,
        last_action=last_action,
        twist_cmd=np.asarray(twist_cmd, dtype=np.float32),
    )
    return obs61, gravity, q_meas


def run_shadow_check(
    onnx_path: Path,
    *,
    frames: int = 50,
    socket_path: Path | None = None,
    state_provider: Callable[[int], dict[str, Any]] | None = None,
    use_sim: bool = False,
    sample_dt_s: float = 0.0,
    max_action_norm: float = 8.0,
    max_joint_delta_rad: float = 1.35,
    max_joint_abs_rad: float = 2.8,
) -> ShadowCheckReport:
    """Run an ONNX policy in read-only shadow mode and grade hardware safety before enabling motors.

    Invariant: NEVER sends any write / motion / intent RPC to `robotd` (`write_commands_sent == 0`).
    """
    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX policy not found: {path}")

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    in0 = inputs[0]
    if len(in0.shape) != 2 or in0.shape[1] != OBS_DIM:
        raise ValueError(f"Shadow check expects 61D observation policy, got input shape {in0.shape}")

    extra_feeds: dict[str, np.ndarray] = {}
    for extra in inputs[1:]:
        shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in extra.shape]
        extra_feeds[extra.name] = np.zeros(shape, dtype=np.float32)

    source = "provider"
    sim_env = None
    client: RobotdClient | None = None

    if state_provider is None:
        if use_sim:
            from margot_duck.contract import quat_rotate_inverse
            from margot_duck.envs.skill_env import MicroDuckSkillEnv

            source = "mujoco_sim"
            sim_env = MicroDuckSkillEnv(skill="stand", backlash=True, use_bam=True, dr_preset="none")
            sim_env.reset(seed=7)
            grav_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)

            def _sim_provider(_idx: int) -> dict[str, Any]:
                assert sim_env is not None
                sim_env.step(np.zeros(ACTION_DIM, dtype=np.float32))
                q, dq = sim_env._read_joint_state()
                proj_g = quat_rotate_inverse(sim_env.data.qpos[3:7], grav_world)
                return {
                    "base_ang_vel": sim_env.data.qvel[3:6].astype(np.float32).tolist(),
                    "projected_gravity": proj_g.astype(np.float32).tolist(),
                    "joint_pos": q.tolist(),
                    "joint_vel": dq.tolist(),
                }

            state_provider = _sim_provider
        else:
            source = "robotd_socket"
            client = RobotdClient(socket_path=socket_path, timeout_s=2.0)

            def _socket_provider(_idx: int) -> dict[str, Any]:
                assert client is not None
                st = client.state()
                return st if isinstance(st, dict) else {}

            state_provider = _socket_provider

    n_frames = max(1, int(frames))
    last_action = np.zeros(ACTION_DIM, dtype=np.float32)
    latencies_ms: list[float] = []
    action_norms: list[float] = []
    gravity_zs: list[float] = []
    max_abs_action = 0.0
    max_delta_rad = 0.0
    finite_ok = True
    joint_range_ok = True
    notes: list[str] = []

    try:
        for i in range(n_frames):
            st = state_provider(i)
            obs61, gravity, q_meas = build_obs_from_robot_state(st, last_action)
            gravity_zs.append(float(gravity[2]))
            if not np.all(np.isfinite(obs61)):
                finite_ok = False
                notes.append(f"Frame {i}: non-finite observation from state stream")
                break
            if float(np.max(np.abs(q_meas))) > max_joint_abs_rad:
                joint_range_ok = False

            feed = {in0.name: obs61.reshape(1, OBS_DIM), **extra_feeds}
            t0 = time.perf_counter()
            outs = sess.run(None, feed)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            act = np.asarray(outs[0], dtype=np.float32).reshape(-1)
            if act.size != ACTION_DIM or not np.all(np.isfinite(act)):
                finite_ok = False
                notes.append(f"Frame {i}: non-finite or wrong-shape shadow action")
                break

            # Preserve LSTM hidden state if recurrent
            if len(outs) > 1 and len(extra_feeds) == len(outs) - 1:
                for extra_name, out_val in zip(extra_feeds.keys(), outs[1:], strict=True):
                    extra_feeds[extra_name] = np.asarray(out_val, dtype=np.float32)

            norm = float(np.linalg.norm(act))
            action_norms.append(norm)
            max_abs_action = max(max_abs_action, float(np.max(np.abs(act))))
            motor_target = DEFAULT_POSE + act * DEFAULT_ACTION_SCALE
            delta = float(np.max(np.abs(motor_target - q_meas)))
            max_delta_rad = max(max_delta_rad, delta)
            last_action = act
            if sample_dt_s > 0.0 and i + 1 < n_frames:
                time.sleep(sample_dt_s)
    finally:
        if sim_env is not None:
            sim_env.close()

    mean_gz = float(np.mean(gravity_zs)) if gravity_zs else 0.0
    gravity_upright_ok = bool(gravity_zs) and mean_gz < -0.70
    mean_norm = float(np.mean(action_norms)) if action_norms else 0.0
    max_norm = float(np.max(action_norms)) if action_norms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    action_norm_ok = max_norm <= max_action_norm and max_delta_rad <= max_joint_delta_rad
    latency_ok = p95_ms < 15.0

    if not finite_ok:
        notes.append("Non-finite observation or ONNX output detected")
    if not gravity_upright_ok:
        notes.append(
            f"Projected gravity z={mean_gz:+.3f} (expected < -0.70 upright); check IMU orientation or robot pose"
        )
    if not joint_range_ok:
        notes.append(f"Measured joint angle exceeded {max_joint_abs_rad:.2f} rad; check servo IDs and zero offsets")
    if max_norm > max_action_norm:
        notes.append(f"Shadow action L2 norm {max_norm:.2f} exceeded safe cap {max_action_norm:.2f}")
    if max_delta_rad > max_joint_delta_rad:
        notes.append(
            f"Shadow target-vs-measured delta {max_delta_rad:.2f} rad exceeded {max_joint_delta_rad:.2f} rad"
        )
    if not latency_ok:
        notes.append(f"p95 ONNX latency {p95_ms:.2f} ms risks missing 20 ms 50 Hz budget")

    if not finite_ok or not gravity_upright_ok or not joint_range_ok:
        verdict: ShadowVerdict = "BLOCK"
    elif not action_norm_ok or not latency_ok:
        verdict = "WARN"
    else:
        verdict = "SAFE_TO_ENABLE"

    return ShadowCheckReport(
        policy_path=str(path),
        source=source,
        verdict=verdict,
        frames_evaluated=len(action_norms),
        write_commands_sent=0,
        finite_ok=finite_ok,
        gravity_upright_ok=gravity_upright_ok,
        joint_range_ok=joint_range_ok,
        action_norm_ok=action_norm_ok,
        latency_ok=latency_ok,
        mean_gravity_z=round(mean_gz, 4),
        mean_action_norm=round(mean_norm, 4),
        max_action_norm=round(max_norm, 4),
        max_abs_action=round(max_abs_action, 4),
        max_joint_delta_rad=round(max_delta_rad, 4),
        p95_latency_ms=round(p95_ms, 3),
        notes=notes,
    )
