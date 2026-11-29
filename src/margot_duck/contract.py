"""Official MicroDuck 61D-obs / 14D-action deployment contract.

Single source of truth matching:
  - pollen-robotics/microduck      (docs/policy-manifest.md, robotd 50 Hz loop)
  - pollen-robotics/microduck_rl   (microduck_constants.py, symmetry.py, infer_policy.py)

Actor observation layout (61 floats, exact hot-swap order — NEVER reorder):
  [ 0: 3] base_ang_vel      (roll, pitch, yaw rad/s — body-frame IMU)
  [ 3: 6] projected_gravity (gx, gy, gz — unit gravity in body frame, upright ~ [0, 0, -1])
  [ 6:20] joint_pos_rel     (14 servos: q_enc - DEFAULT_POSE, rad)
  [20:34] joint_vel         (14 servos: dq_enc, rad/s)
  [34:48] last_action       (14 previous policy outputs)
  [48:51] twist_cmd         (lin_vel_x [m/s], lin_vel_y [m/s], ang_vel_z [rad/s])
  [51:55] head_pose_cmd     (neck_pitch, head_pitch, head_yaw, head_roll deltas [rad])
  [55:61] body_pose_cmd     (x, y, z [m], roll, pitch, yaw [rad] deltas)

Action layout (14 floats):
  motor_target = DEFAULT_POSE + action * action_scale   (default action_scale = 1.0)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# Workspace & upstream asset resolution
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_UPSTREAM_RL_DIR: Path = REPO_ROOT / ".upstream" / "microduck_rl"
OFFICIAL_POLICIES_DIR: Path = REPO_ROOT / "policies" / "official"


def get_microduck_rl_dir() -> Path:
    """Resolve the pollen-robotics/microduck_rl checkout providing MJCFs & meshes."""
    env_override = os.environ.get("MICRODUCK_RL_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()
    if DEFAULT_UPSTREAM_RL_DIR.exists():
        return DEFAULT_UPSTREAM_RL_DIR
    sibling = REPO_ROOT.parent / "microduck_rl"
    if sibling.exists():
        return sibling
    return DEFAULT_UPSTREAM_RL_DIR


def get_robot_assets_dir() -> Path:
    return get_microduck_rl_dir() / "src" / "mjlab_microduck" / "robot" / "microduck"


ModelVariant = Literal[
    "walk",
    "groundcontact",
    "allcollisions",
    "walk_backlash",
    "groundcontact_backlash",
    "allcollisions_backlash",
    "rollers",
    "rollers_backlash",
    "ball",
]

_VARIANT_FILES: dict[str, tuple[str, ...]] = {
    "walk": ("scene_walk.xml", "robot_walk.xml"),
    "groundcontact": ("scene.xml", "robot_groundcontact.xml"),
    "allcollisions": ("robot_allcollisions.xml", "scene.xml"),
    "walk_backlash": ("robot_walk_backlash.xml",),
    "groundcontact_backlash": ("robot_groundcontact_backlash.xml",),
    "allcollisions_backlash": ("robot_allcollisions_backlash.xml",),
    "rollers": ("scene_rollers.xml", "robot_groundcontact_rollers.xml"),
    "rollers_backlash": ("robot_groundcontact_rollers_backlash.xml",),
    "ball": ("scene_ball.xml",),
}


def resolve_model_xml(variant: ModelVariant = "walk") -> Path:
    """Return the path to the requested upstream MJCF scene/robot XML."""
    assets = get_robot_assets_dir()
    candidates = _VARIANT_FILES.get(variant)
    if candidates is None:
        raise ValueError(f"Unknown model variant {variant!r}; choose from {sorted(_VARIANT_FILES)}")
    for fname in candidates:
        path = assets / fname
        if path.exists():
            return path
    raise FileNotFoundError(
        f"MicroDuck MJCF for variant '{variant}' not found in {assets}. "
        "Run `./scripts/setup.sh` or set MICRODUCK_RL_DIR."
    )


# ---------------------------------------------------------------------------
# Robot hardware & control contract
# ---------------------------------------------------------------------------

ROBOT_MODEL = "microduck"
ROBOT_HW_REV = 1
ROBOT_SERVOS = "xl330"

PHYSICS_DT = 0.005  # 200 Hz physics
DECIMATION = 4  # 4 physics substeps per policy tick
CTRL_DT = PHYSICS_DT * DECIMATION  # 0.02 s -> 50 Hz control loop
CTRL_HZ = 50

OBS_DIM = 61
PROPRIO_DIM = 48
CMD_DIM = 13
ACTION_DIM = 14
NUM_JOINTS = 14

# Official Microduck Arena & robotd ONNX safety limits
MAX_ONNX_SIZE_BYTES = 64 * 1024 * 1024  # 64 MiB

# Joint ordering (0-4 left leg, 5-8 neck/head, 9-13 right leg)
JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

LEFT_LEG_IDS = np.array([0, 1, 2, 3, 4], dtype=np.int64)
HEAD_JOINT_IDS = np.array([5, 6, 7, 8], dtype=np.int64)
RIGHT_LEG_IDS = np.array([9, 10, 11, 12, 13], dtype=np.int64)
LEG_JOINT_IDS = np.array([0, 1, 2, 3, 4, 9, 10, 11, 12, 13], dtype=np.int64)

# STAND2 pose (matches HOME_FRAME in upstream microduck_constants.py & STAND keyframe)
DEFAULT_POSE = np.array(
    [
        0.0,      # 0: left_hip_yaw
        -0.0873,  # 1: left_hip_roll
        -0.4579,  # 2: left_hip_pitch
        -0.0049,  # 3: left_knee
        0.4530,   # 4: left_ankle
        0.3491,   # 5: neck_pitch
        0.3491,   # 6: head_pitch
        0.0,      # 7: head_yaw
        0.0,      # 8: head_roll
        0.0,      # 9: right_hip_yaw
        0.0873,   # 10: right_hip_roll
        0.4579,   # 11: right_hip_pitch
        0.0049,   # 12: right_knee
        -0.4530,  # 13: right_ankle
    ],
    dtype=np.float32,
)

# Seated reference pose (matches SIT keyframe in upstream scene_walk.xml)
SEATED_POSE = np.array(
    [
        0.0, 0.0, -0.5236, 1.0472, 0.0,   # left leg tucked
        0.5, 1.6, 0.0, 0.0,               # head neutral seated
        0.0, 0.0, 0.5236, -1.0472, 0.0,   # right leg tucked
    ],
    dtype=np.float32,
)

# Exact trunk heights measured from upstream scene_walk.xml STAND/SIT keyframes (m)
NOMINAL_STAND_Z = 0.120
NOMINAL_SIT_Z = 0.070

# Safe velocity envelope trained in official walking policies
LIN_VEL_X_RANGE = (-0.4, 0.4)
LIN_VEL_Y_RANGE = (-0.3, 0.3)
ANG_VEL_Z_RANGE = (-1.0, 1.0)

# Head & body command envelopes (matching infer_policy.py & velocity env cfg)
HEAD_CMD_KEEPALIVE_RANGES = (
    (-0.05, 0.05),
    (-0.05, 0.05),
    (-0.07, 0.07),
    (-0.015, 0.015),
)
HEAD_CMD_FULL_RANGES = (
    (-0.35, 0.35),
    (-0.45, 0.45),
    (-0.60, 0.60),
    (-0.30, 0.30),
)
BODY_CMD_KEEPALIVE_RANGES = (
    (-0.005, 0.005),
    (-0.005, 0.005),
    (-0.005, 0.005),
    (-0.05, 0.05),
    (-0.05, 0.05),
    (-0.05, 0.05),
)
BODY_CMD_MAX_XY = 0.02
BODY_CMD_MAX_Z = 0.03
BODY_CMD_MAX_ANGLE = math.radians(30.0)

# Actor observation uniform noise magnitudes (from upstream velocity_env_cfg.py)
NOISE_GYRO = 0.03
NOISE_GRAVITY = 0.01
NOISE_JOINT_POS = 0.001
NOISE_JOINT_VEL = 0.25

# ---------------------------------------------------------------------------
# Bilateral (left-right) symmetry permutation & sign tables
# Matches pollen-robotics/microduck_rl/src/mjlab_microduck/tasks/symmetry.py
# ---------------------------------------------------------------------------

JOINT_SYM_PERM = np.array([9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4], dtype=np.int64)
JOINT_SYM_SIGN = np.array(
    [-1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1], dtype=np.float32
)

OBS_SYM_PERM = np.array(
    [0, 1, 2]
    + [3, 4, 5]
    + [6 + int(j) for j in JOINT_SYM_PERM]
    + [20 + int(j) for j in JOINT_SYM_PERM]
    + [34 + int(j) for j in JOINT_SYM_PERM]
    + [48, 49, 50]
    + [51, 52, 53, 54]
    + [55, 56, 57, 58, 59, 60],
    dtype=np.int64,
)

OBS_SYM_SIGN = np.array(
    [-1.0, 1.0, -1.0]
    + [1.0, -1.0, 1.0]
    + JOINT_SYM_SIGN.tolist()
    + JOINT_SYM_SIGN.tolist()
    + JOINT_SYM_SIGN.tolist()
    + [1.0, -1.0, -1.0]
    + [1.0, 1.0, -1.0, -1.0]
    + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
    dtype=np.float32,
)


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Reflect a 61D observation (or batch [..., 61]) across the sagittal plane."""
    return obs[..., OBS_SYM_PERM] * OBS_SYM_SIGN


def mirror_action(action: np.ndarray) -> np.ndarray:
    """Reflect a 14D action (or batch [..., 14]) across the sagittal plane."""
    return action[..., JOINT_SYM_PERM] * JOINT_SYM_SIGN


# ---------------------------------------------------------------------------
# Fast quaternion & observation helpers
# ---------------------------------------------------------------------------


def quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3-vector `vec` from world frame into body frame given quat [w, x, y, z]."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    v0, v1, v2 = float(vec[0]), float(vec[1]), float(vec[2])
    t0 = (y * v2 - z * v1) * 2.0
    t1 = (z * v0 - x * v2) * 2.0
    t2 = (x * v1 - y * v0) * 2.0
    return np.array(
        (
            v0 - w * t0 + (y * t2 - z * t1),
            v1 - w * t1 + (z * t0 - x * t2),
            v2 - w * t2 + (x * t1 - y * t0),
        ),
        dtype=np.float32,
    )


def quat_rotate(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3-vector `vec` from body frame into world frame given quat [w, x, y, z]."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    v0, v1, v2 = float(vec[0]), float(vec[1]), float(vec[2])
    t0 = (y * v2 - z * v1) * 2.0
    t1 = (z * v0 - x * v2) * 2.0
    t2 = (x * v1 - y * v0) * 2.0
    return np.array(
        (
            v0 + w * t0 + (y * t2 - z * t1),
            v1 + w * t1 + (z * t0 - x * t2),
            v2 + w * t2 + (x * t1 - y * t0),
        ),
        dtype=np.float32,
    )


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def euler_rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw in rad) to wxyz quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def quat_to_euler_rpy(quat_wxyz: np.ndarray) -> tuple[float, float, float]:
    """Convert wxyz quaternion to (roll, pitch, yaw) in radians."""
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def build_observation(
    base_ang_vel: np.ndarray,
    projected_gravity: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    last_action: np.ndarray,
    twist_cmd: np.ndarray,
    head_cmd: np.ndarray | None = None,
    body_cmd: np.ndarray | None = None,
) -> np.ndarray:
    """Pack the canonical 61-float MicroDuck actor observation vector."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:3] = base_ang_vel
    obs[3:6] = projected_gravity
    obs[6:20] = joint_pos - DEFAULT_POSE
    obs[20:34] = joint_vel
    obs[34:48] = last_action
    obs[48:51] = twist_cmd
    if head_cmd is not None:
        obs[51:55] = head_cmd
    if body_cmd is not None:
        obs[55:61] = body_cmd
    return obs
