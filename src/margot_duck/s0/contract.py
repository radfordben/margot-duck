"""Margot S0 unified walking + 21-emotion policy contract.

Inspired by Anas Houssaini's `duck-s0` architecture and tailored to Pollen Robotics
MicroDuck (14 body/leg/head XL330 joints + beak, 50 Hz control loop):

- Keeps the standard MicroDuck 61D/14D contract (`margot_duck.contract`) completely untouched.
- Defines the S0 119D observation / 10D leg-action contract where head (4 joints) and beak
  follow the 50 Hz reference player directly, and the 119 -> 512 -> 256 -> 128 -> 10 MLP
  balances the legs underneath the 38%-mass head while walking or performing standing emotions.

S0 observation layout (119 floats):
  [  0: 48] proprio         (base_ang_vel(3), projected_gravity(3), joint_pos_rel(14),
                             joint_vel(14), last_action(14))
  [ 48: 51] twist_cmd       (vx [m/s], vy [m/s], vyaw [rad/s])
  [ 51: 73] ref_now         (q_ref_rel(14), body_pose_ref(6), foot_lift_ref(2))
  [ 73: 95] ref_future      (+0.2 s lookahead: q_ref_rel(14), body_pose_ref(6), foot_lift_ref(2))
  [ 95: 97] phase           (sin(2*pi*phase), cos(2*pi*phase))
  [ 97:118] emotion_one_hot (21 classes)
  [118:119] standing_gate   (1.0 = full-body standing emotion, 0.0 = walking + head/beak emotion)

S0 action layout (10 floats):
  [0:5]  left leg deltas relative to DEFAULT_POSE  (joints 0..4)
  [5:10] right leg deltas relative to DEFAULT_POSE (joints 9..13)
  Head joints (5..8) follow `ref_now.q_ref_rel[5:9]` directly; beak follows `ref_now.beak`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from margot_duck.contract import CTRL_DT, DEFAULT_POSE, NUM_JOINTS, PROPRIO_DIM

S0_OBS_DIM = 119
S0_LEG_ACTION_DIM = 10
S0_REF_FRAME_DIM = 22  # 14 joint deltas + 6 body pose + 2 foot lifts
S0_LOOKAHEAD_S = 0.20
S0_CROSSFADE_S = 0.50
S0_GATE_RAMP_S = 0.40
S0_MAX_FOOT_LIFT_S = 0.30
S0_TAKES_PER_EMOTION = 4

LEG_JOINT_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_JOINT_INDICES: tuple[int, ...] = (5, 6, 7, 8)
LEFT_LEG_SLICE = slice(0, 5)
HEAD_SLICE = slice(5, 9)
RIGHT_LEG_SLICE = slice(9, 14)

EMOTION_NAMES: tuple[str, ...] = (
    "neutral",
    "happy",
    "excited",
    "curious",
    "proud",
    "shy",
    "sad",
    "angry",
    "surprised",
    "confused",
    "sleepy",
    "playful",
    "laugh",
    "mock",
    "yes",
    "no",
    "greeting",
    "alert",
    "scared",
    "affection",
    "victory",
)
NUM_EMOTIONS = len(EMOTION_NAMES)
EMOTION_TO_ID: dict[str, int] = {name: i for i, name in enumerate(EMOTION_NAMES)}

assert NUM_EMOTIONS == 21
assert PROPRIO_DIM + 3 + S0_REF_FRAME_DIM * 2 + 2 + NUM_EMOTIONS + 1 == S0_OBS_DIM


@dataclass(frozen=True)
class S0RefFrame:
    """Single 50 Hz reference tick emitted by `S0ReferencePlayer`."""

    q_ref_rel_now: np.ndarray  # (14,) joint targets relative to DEFAULT_POSE [rad]
    body_pose_now: np.ndarray  # (6,)  [x, y, z (m), roll, pitch, yaw (rad)] deltas
    foot_lift_now: np.ndarray  # (2,)  [left_lift_m, right_lift_m] (>= 0)
    q_ref_rel_future: np.ndarray  # (14,) +0.2 s lookahead
    body_pose_future: np.ndarray  # (6,)  +0.2 s lookahead
    foot_lift_future: np.ndarray  # (2,)  +0.2 s lookahead
    beak: float  # [0, 1] beak opening
    phase: float  # [0, 1) take phase
    emotion_id: int  # 0..20
    gate: float  # [0, 1] standing emotion gate

    def pack_now(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.q_ref_rel_now, dtype=np.float32),
                np.asarray(self.body_pose_now, dtype=np.float32),
                np.asarray(self.foot_lift_now, dtype=np.float32),
            ]
        )

    def pack_future(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.q_ref_rel_future, dtype=np.float32),
                np.asarray(self.body_pose_future, dtype=np.float32),
                np.asarray(self.foot_lift_future, dtype=np.float32),
            ]
        )


def build_s0_obs(
    proprio_48: np.ndarray,
    twist_cmd: np.ndarray,
    ref: S0RefFrame,
) -> np.ndarray:
    """Assemble the 119D normalized-ready S0 actor observation vector."""
    obs = np.zeros(S0_OBS_DIM, dtype=np.float32)
    obs[0:48] = np.asarray(proprio_48, dtype=np.float32).reshape(48)
    obs[48:51] = np.asarray(twist_cmd, dtype=np.float32).reshape(3)
    obs[51:73] = ref.pack_now()
    obs[73:95] = ref.pack_future()
    angle = 2.0 * np.pi * float(ref.phase)
    obs[95] = float(np.sin(angle))
    obs[96] = float(np.cos(angle))
    if 0 <= ref.emotion_id < NUM_EMOTIONS:
        obs[97 + ref.emotion_id] = 1.0
    obs[118] = float(np.clip(ref.gate, 0.0, 1.0))
    return obs


def combine_leg_and_head_action(
    leg_action_10: np.ndarray,
    head_ref_rel_4: np.ndarray,
) -> np.ndarray:
    """Merge 10D leg policy output with 4D direct head reference into a 14D MicroDuck action.

    Both inputs are deltas relative to `DEFAULT_POSE` (matching `action_scale = 1.0`).
    """
    leg = np.asarray(leg_action_10, dtype=np.float32).reshape(S0_LEG_ACTION_DIM)
    head = np.asarray(head_ref_rel_4, dtype=np.float32).reshape(4)
    full = np.zeros(NUM_JOINTS, dtype=np.float32)
    full[0:5] = leg[0:5]
    full[5:9] = head
    full[9:14] = leg[5:10]
    return full


def extract_leg_action(full_action_14: np.ndarray) -> np.ndarray:
    """Extract the 10D leg action slice from a 14D full-body action."""
    arr = np.asarray(full_action_14, dtype=np.float32).reshape(NUM_JOINTS)
    return np.concatenate([arr[0:5], arr[9:14]]).astype(np.float32)


def default_leg_pose() -> np.ndarray:
    return np.concatenate([DEFAULT_POSE[0:5], DEFAULT_POSE[9:14]]).astype(np.float32)


def lookahead_steps() -> int:
    return max(1, int(round(S0_LOOKAHEAD_S / CTRL_DT)))
