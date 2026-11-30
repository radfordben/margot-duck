"""Procedural choreographer for Margot S0: 21 emotions x 4 looping takes + beak track.

Each emotion defines:
  - Base posture (body z offset, body pitch/roll/yaw, neck/head baseline)
  - Style & rhythmic gesture grammar (periodic harmonics so every take loops seamlessly!)
  - Optional brief foot lifts (strictly capped <= 0.30 s, for bouncy/emphatic emotions)
  - Synchronized beak track [0, 1]

Raw takes generated here are passed through `balance.py` (MuJoCo whole-body IK + ZMP
balance pass + XL330 velocity/position limits) before training or playback.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from margot_duck.contract import CTRL_DT, CTRL_HZ
from margot_duck.s0.contract import (
    EMOTION_NAMES,
    S0_MAX_FOOT_LIFT_S,
    S0_TAKES_PER_EMOTION,
)


@dataclass(frozen=True)
class EmotionSpec:
    """Declarative choreography specification for one emotion class."""

    name: str
    category: str  # "calm" | "expressive" | "bouncy"
    duration_s: float  # exact loop period (seconds)
    # Base posture offsets relative to standing home
    base_z: float = 0.0  # trunk z offset [m] (- crouch, + tall)
    base_pitch: float = 0.0  # trunk pitch [rad] (+ forward bow, - lean back)
    base_roll: float = 0.0  # trunk roll [rad]
    base_yaw: float = 0.0  # trunk yaw [rad]
    base_neck: float = 0.0  # neck_pitch delta [rad] (+ down, - up)
    base_head_pitch: float = 0.0  # head_pitch delta [rad] (+ beak down, - beak up)
    base_head_yaw: float = 0.0  # head_yaw delta [rad]
    base_head_roll: float = 0.0  # head_roll delta [rad]
    # Primary harmonic gesture amplitudes (integer harmonics guarantee seamless loop!)
    bob_z_amp: float = 0.0
    bob_freq_mult: int = 2
    pitch_amp: float = 0.0
    pitch_freq_mult: int = 1
    roll_amp: float = 0.0
    roll_freq_mult: int = 1
    yaw_amp: float = 0.0
    yaw_freq_mult: int = 1
    neck_amp: float = 0.0
    neck_freq_mult: int = 2
    head_pitch_amp: float = 0.0
    head_pitch_freq_mult: int = 2
    head_yaw_amp: float = 0.0
    head_yaw_freq_mult: int = 1
    head_roll_amp: float = 0.0
    head_roll_freq_mult: int = 2
    # Brief foot lifts (only on bouncy/emphatic emotions, <= 0.30 s each)
    foot_lift_m: float = 0.0  # peak lift height [m] (0.0 = double support throughout)
    foot_lift_count: int = 0  # number of alternating lifts per loop
    foot_lift_dur_s: float = 0.24  # strictly <= 0.30 s
    # Beak expressiveness [0, 1]
    beak_base: float = 0.0
    beak_amp: float = 0.0
    beak_freq_mult: int = 2


@dataclass(frozen=True)
class RawTake:
    """Unbalanced procedural take at 50 Hz (exact loop length T)."""

    emotion_name: str
    emotion_id: int
    take_idx: int
    duration_s: float
    # Desired trunk pose deltas relative to home standing [x, y, z, roll, pitch, yaw]
    body_pose: np.ndarray  # (T, 6)
    # Desired head joint deltas relative to DEFAULT_POSE [neck, head_pitch, head_yaw, head_roll]
    head_rel: np.ndarray  # (T, 4)
    # Desired foot lifts [left_m, right_m] (>= 0)
    foot_lift: np.ndarray  # (T, 2)
    # Synchronized beak opening [0, 1]
    beak: np.ndarray  # (T,)


# 21 distinct emotions spanning calm, expressive social cues, and bouncy/energetic takes.
EMOTION_SPECS: tuple[EmotionSpec, ...] = (
    EmotionSpec(
        name="neutral",
        category="calm",
        duration_s=3.0,
        bob_z_amp=0.002,
        bob_freq_mult=1,
        head_yaw_amp=0.06,
        head_yaw_freq_mult=1,
        head_pitch_amp=0.03,
        head_pitch_freq_mult=1,
    ),
    EmotionSpec(
        name="happy",
        category="bouncy",
        duration_s=2.4,
        base_z=0.003,
        base_head_pitch=-0.12,
        bob_z_amp=0.008,
        bob_freq_mult=3,
        roll_amp=0.06,
        roll_freq_mult=2,
        head_yaw_amp=0.28,
        head_yaw_freq_mult=2,
        head_roll_amp=0.14,
        head_roll_freq_mult=2,
        foot_lift_m=0.012,
        foot_lift_count=2,
        foot_lift_dur_s=0.22,
        beak_base=0.15,
        beak_amp=0.45,
        beak_freq_mult=3,
    ),
    EmotionSpec(
        name="excited",
        category="bouncy",
        duration_s=2.0,
        base_z=0.004,
        base_head_pitch=-0.18,
        bob_z_amp=0.011,
        bob_freq_mult=4,
        roll_amp=0.08,
        roll_freq_mult=2,
        head_yaw_amp=0.42,
        head_yaw_freq_mult=3,
        head_pitch_amp=0.14,
        head_pitch_freq_mult=4,
        head_roll_amp=0.18,
        head_roll_freq_mult=3,
        foot_lift_m=0.016,
        foot_lift_count=2,
        foot_lift_dur_s=0.24,
        beak_base=0.25,
        beak_amp=0.65,
        beak_freq_mult=4,
    ),
    EmotionSpec(
        name="curious",
        category="expressive",
        duration_s=3.0,
        base_z=-0.004,
        base_pitch=0.05,
        base_neck=0.10,
        base_head_pitch=-0.10,
        roll_amp=0.05,
        roll_freq_mult=1,
        head_yaw_amp=0.45,
        head_yaw_freq_mult=1,
        head_roll_amp=0.30,
        head_roll_freq_mult=1,
        head_pitch_amp=0.12,
        head_pitch_freq_mult=2,
        beak_base=0.05,
        beak_amp=0.20,
        beak_freq_mult=2,
    ),
    EmotionSpec(
        name="proud",
        category="calm",
        duration_s=2.8,
        base_z=0.006,
        base_pitch=-0.06,
        base_neck=-0.16,
        base_head_pitch=-0.20,
        bob_z_amp=0.004,
        bob_freq_mult=1,
        yaw_amp=0.08,
        yaw_freq_mult=1,
        head_yaw_amp=0.22,
        head_yaw_freq_mult=1,
        beak_base=0.10,
        beak_amp=0.25,
        beak_freq_mult=1,
    ),
    EmotionSpec(
        name="shy",
        category="calm",
        duration_s=3.2,
        base_z=-0.014,
        base_pitch=0.06,
        base_neck=0.20,
        base_head_pitch=0.22,
        base_head_yaw=0.28,
        base_head_roll=-0.16,
        roll_amp=0.04,
        roll_freq_mult=1,
        head_yaw_amp=0.16,
        head_yaw_freq_mult=1,
        head_pitch_amp=0.08,
        head_pitch_freq_mult=1,
        beak_base=0.0,
        beak_amp=0.08,
        beak_freq_mult=1,
    ),
    EmotionSpec(
        name="sad",
        category="calm",
        duration_s=3.6,
        base_z=-0.018,
        base_pitch=0.08,
        base_neck=0.32,
        base_head_pitch=0.34,
        bob_z_amp=0.004,
        bob_freq_mult=1,
        head_roll_amp=0.12,
        head_roll_freq_mult=1,
        head_pitch_amp=0.08,
        head_pitch_freq_mult=1,
        beak_base=0.0,
        beak_amp=0.12,
        beak_freq_mult=1,
    ),
    EmotionSpec(
        name="angry",
        category="bouncy",
        duration_s=2.2,
        base_z=-0.010,
        base_pitch=0.09,
        base_neck=0.14,
        base_head_pitch=-0.18,
        bob_z_amp=0.008,
        bob_freq_mult=3,
        pitch_amp=0.06,
        pitch_freq_mult=3,
        head_yaw_amp=0.38,
        head_yaw_freq_mult=3,
        head_pitch_amp=0.16,
        head_pitch_freq_mult=3,
        foot_lift_m=0.014,
        foot_lift_count=2,
        foot_lift_dur_s=0.22,
        beak_base=0.30,
        beak_amp=0.70,
        beak_freq_mult=3,
    ),
    EmotionSpec(
        name="surprised",
        category="bouncy",
        duration_s=2.2,
        base_z=0.006,
        base_pitch=-0.07,
        base_neck=-0.18,
        base_head_pitch=-0.22,
        bob_z_amp=0.012,
        bob_freq_mult=2,
        pitch_amp=0.07,
        pitch_freq_mult=2,
        head_pitch_amp=0.22,
        head_pitch_freq_mult=2,
        head_roll_amp=0.16,
        head_roll_freq_mult=1,
        foot_lift_m=0.012,
        foot_lift_count=1,
        foot_lift_dur_s=0.20,
        beak_base=0.40,
        beak_amp=0.55,
        beak_freq_mult=2,
    ),
    EmotionSpec(
        name="confused",
        category="expressive",
        duration_s=2.8,
        base_z=-0.004,
        roll_amp=0.06,
        roll_freq_mult=1,
        head_roll_amp=0.34,
        head_roll_freq_mult=1,
        head_yaw_amp=0.32,
        head_yaw_freq_mult=2,
        head_pitch_amp=0.10,
        head_pitch_freq_mult=1,
        beak_base=0.05,
        beak_amp=0.20,
        beak_freq_mult=1,
    ),
    EmotionSpec(
        name="sleepy",
        category="calm",
        duration_s=4.0,
        base_z=-0.016,
        base_pitch=0.05,
        base_neck=0.24,
        base_head_pitch=0.24,
        bob_z_amp=0.006,
        bob_freq_mult=1,
        neck_amp=0.16,
        neck_freq_mult=1,
        head_pitch_amp=0.20,
        head_pitch_freq_mult=1,
        head_roll_amp=0.14,
        head_roll_freq_mult=1,
        beak_base=0.10,
        beak_amp=0.45,
        beak_freq_mult=1,
    ),
    EmotionSpec(
        name="playful",
        category="bouncy",
        duration_s=2.4,
        base_z=-0.006,
        bob_z_amp=0.010,
        bob_freq_mult=3,
        roll_amp=0.09,
        roll_freq_mult=2,
        yaw_amp=0.10,
        yaw_freq_mult=1,
        head_yaw_amp=0.36,
        head_yaw_freq_mult=2,
        head_roll_amp=0.22,
        head_roll_freq_mult=2,
        foot_lift_m=0.015,
        foot_lift_count=2,
        foot_lift_dur_s=0.24,
        beak_base=0.15,
        beak_amp=0.50,
        beak_freq_mult=3,
    ),
    EmotionSpec(
        name="laugh",
        category="bouncy",
        duration_s=2.4,
        base_z=-0.004,
        base_pitch=-0.04,
        base_head_pitch=-0.26,
        bob_z_amp=0.009,
        bob_freq_mult=4,
        pitch_amp=0.05,
        pitch_freq_mult=4,
        head_yaw_amp=0.36,
        head_yaw_freq_mult=2,
        head_pitch_amp=0.14,
        head_pitch_freq_mult=4,
        beak_base=0.25,
        beak_amp=0.65,
        beak_freq_mult=4,
    ),
    EmotionSpec(
        name="mock",
        category="expressive",
        duration_s=2.4,
        base_z=-0.004,
        base_head_pitch=-0.20,
        bob_z_amp=0.006,
        bob_freq_mult=4,
        roll_amp=0.07,
        roll_freq_mult=2,
        head_roll_amp=0.28,
        head_roll_freq_mult=3,
        head_yaw_amp=0.24,
        head_yaw_freq_mult=2,
        beak_base=0.20,
        beak_amp=0.60,
        beak_freq_mult=4,
    ),
    EmotionSpec(
        name="yes",
        category="expressive",
        duration_s=2.0,
        bob_z_amp=0.005,
        bob_freq_mult=3,
        pitch_amp=0.04,
        pitch_freq_mult=3,
        neck_amp=0.18,
        neck_freq_mult=3,
        head_pitch_amp=0.34,
        head_pitch_freq_mult=3,
        beak_base=0.10,
        beak_amp=0.35,
        beak_freq_mult=3,
    ),
    EmotionSpec(
        name="no",
        category="expressive",
        duration_s=2.0,
        base_head_pitch=-0.04,
        yaw_amp=0.06,
        yaw_freq_mult=3,
        head_yaw_amp=0.52,
        head_yaw_freq_mult=3,
        head_roll_amp=0.10,
        head_roll_freq_mult=3,
        beak_base=0.08,
        beak_amp=0.30,
        beak_freq_mult=3,
    ),
    EmotionSpec(
        name="greeting",
        category="expressive",
        duration_s=2.6,
        base_z=-0.005,
        base_pitch=0.08,
        pitch_amp=0.08,
        pitch_freq_mult=1,
        bob_z_amp=0.007,
        bob_freq_mult=1,
        neck_amp=0.20,
        neck_freq_mult=1,
        head_pitch_amp=0.24,
        head_pitch_freq_mult=1,
        head_yaw_amp=0.18,
        head_yaw_freq_mult=2,
        beak_base=0.15,
        beak_amp=0.45,
        beak_freq_mult=2,
    ),
    EmotionSpec(
        name="alert",
        category="expressive",
        duration_s=2.4,
        base_z=0.006,
        base_neck=-0.16,
        base_head_pitch=-0.12,
        yaw_amp=0.09,
        yaw_freq_mult=2,
        head_yaw_amp=0.58,
        head_yaw_freq_mult=2,
        head_pitch_amp=0.08,
        head_pitch_freq_mult=2,
        beak_base=0.05,
        beak_amp=0.15,
        beak_freq_mult=2,
    ),
    EmotionSpec(
        name="scared",
        category="bouncy",
        duration_s=2.2,
        base_z=-0.020,
        base_pitch=-0.06,
        base_neck=-0.08,
        base_head_pitch=0.16,
        bob_z_amp=0.007,
        bob_freq_mult=4,
        roll_amp=0.05,
        roll_freq_mult=4,
        head_yaw_amp=0.30,
        head_yaw_freq_mult=4,
        head_roll_amp=0.14,
        head_roll_freq_mult=4,
        foot_lift_m=0.010,
        foot_lift_count=2,
        foot_lift_dur_s=0.18,
        beak_base=0.20,
        beak_amp=0.40,
        beak_freq_mult=4,
    ),
    EmotionSpec(
        name="affection",
        category="calm",
        duration_s=3.2,
        base_z=-0.006,
        base_head_pitch=-0.08,
        bob_z_amp=0.005,
        bob_freq_mult=1,
        roll_amp=0.07,
        roll_freq_mult=1,
        head_roll_amp=0.26,
        head_roll_freq_mult=1,
        head_yaw_amp=0.22,
        head_yaw_freq_mult=1,
        neck_amp=0.10,
        neck_freq_mult=2,
        beak_base=0.10,
        beak_amp=0.25,
        beak_freq_mult=2,
    ),
    EmotionSpec(
        name="victory",
        category="bouncy",
        duration_s=2.4,
        base_z=0.005,
        base_pitch=-0.05,
        base_neck=-0.16,
        base_head_pitch=-0.28,
        bob_z_amp=0.011,
        bob_freq_mult=3,
        roll_amp=0.08,
        roll_freq_mult=2,
        yaw_amp=0.08,
        yaw_freq_mult=1,
        head_yaw_amp=0.34,
        head_yaw_freq_mult=2,
        head_roll_amp=0.18,
        head_roll_freq_mult=2,
        foot_lift_m=0.016,
        foot_lift_count=2,
        foot_lift_dur_s=0.24,
        beak_base=0.30,
        beak_amp=0.65,
        beak_freq_mult=3,
    ),
)

assert tuple(s.name for s in EMOTION_SPECS) == EMOTION_NAMES


def _raised_cosine_pulse(t: np.ndarray, t_center: float, dur_s: float, period_s: float) -> np.ndarray:
    """Smooth periodic C1 pulse of exact width `dur_s` centered at `t_center`."""
    half = 0.5 * min(dur_s, S0_MAX_FOOT_LIFT_S)
    # Periodic signed distance on [0, period_s)
    dt = ((t - t_center + 0.5 * period_s) % period_s) - 0.5 * period_s
    inside = np.abs(dt) < half
    out = np.zeros_like(t, dtype=np.float32)
    out[inside] = 0.5 * (1.0 + np.cos(np.pi * dt[inside] / half))
    return out


def generate_raw_take(
    spec: EmotionSpec,
    emotion_id: int,
    take_idx: int,
    rng: np.random.Generator,
    amplitude_scale: float = 1.0,
) -> RawTake:
    """Generate one seamlessly looping procedural take for `spec`."""
    n_steps = max(25, int(round(spec.duration_s * CTRL_HZ)))
    period_s = n_steps * CTRL_DT
    t = np.arange(n_steps, dtype=np.float32) * CTRL_DT
    phase = t / period_s  # [0, 1)
    omega = 2.0 * np.pi * phase

    # Subtle per-take stylistic variation (4 distinct takes per emotion)
    amp_var = amplitude_scale * float(rng.uniform(0.85, 1.12))
    ph_shift = float(rng.uniform(0.0, 2.0 * np.pi))
    yaw_sign = -1.0 if (take_idx % 2 == 1 and abs(spec.base_head_yaw) > 0.05) else 1.0
    sec_amp = 0.22 * amp_var  # secondary harmonic nuance

    body_pose = np.zeros((n_steps, 6), dtype=np.float32)
    # z, roll, pitch, yaw (x, y solved in balance.py for ZMP!)
    body_pose[:, 2] = spec.base_z * amplitude_scale + amp_var * spec.bob_z_amp * (
        np.sin(spec.bob_freq_mult * omega + ph_shift)
        + 0.2 * np.sin((spec.bob_freq_mult + 1) * omega + 0.5 * ph_shift)
    )
    body_pose[:, 3] = spec.base_roll * yaw_sign + amp_var * spec.roll_amp * np.sin(
        spec.roll_freq_mult * omega + ph_shift
    )
    body_pose[:, 4] = spec.base_pitch * amplitude_scale + amp_var * spec.pitch_amp * np.sin(
        spec.pitch_freq_mult * omega + ph_shift
    )
    body_pose[:, 5] = spec.base_yaw * yaw_sign + amp_var * spec.yaw_amp * np.sin(
        spec.yaw_freq_mult * omega + 0.3 * ph_shift
    )

    head_rel = np.zeros((n_steps, 4), dtype=np.float32)
    head_rel[:, 0] = spec.base_neck * amplitude_scale + amp_var * spec.neck_amp * np.sin(
        spec.neck_freq_mult * omega + ph_shift
    )
    head_rel[:, 1] = spec.base_head_pitch * amplitude_scale + amp_var * spec.head_pitch_amp * (
        np.sin(spec.head_pitch_freq_mult * omega + ph_shift)
        + sec_amp * 0.3 * np.cos((spec.head_pitch_freq_mult + 1) * omega)
    )
    head_rel[:, 2] = spec.base_head_yaw * yaw_sign + amp_var * spec.head_yaw_amp * np.sin(
        spec.head_yaw_freq_mult * omega + ph_shift + 0.4
    )
    head_rel[:, 3] = spec.base_head_roll * yaw_sign + amp_var * spec.head_roll_amp * np.sin(
        spec.head_roll_freq_mult * omega + ph_shift + 0.8
    )

    foot_lift = np.zeros((n_steps, 2), dtype=np.float32)
    if spec.foot_lift_m > 0.0 and spec.foot_lift_count > 0:
        dur = min(spec.foot_lift_dur_s, S0_MAX_FOOT_LIFT_S)
        lift_h = spec.foot_lift_m * amp_var
        for k in range(spec.foot_lift_count):
            # Alternate left / right foot with ample double-support recovery between lifts
            foot_idx = (k + take_idx) % 2
            t_center = period_s * (k + 0.5) / spec.foot_lift_count
            pulse = _raised_cosine_pulse(t, t_center, dur, period_s)
            foot_lift[:, foot_idx] = np.maximum(foot_lift[:, foot_idx], lift_h * pulse)

    # Beak synchronized to emotion beat
    beak_wave = 0.5 * (1.0 + np.sin(spec.beak_freq_mult * omega + ph_shift))
    beak = np.clip(spec.beak_base + amp_var * spec.beak_amp * (beak_wave ** 1.5), 0.0, 1.0).astype(
        np.float32
    )

    return RawTake(
        emotion_name=spec.name,
        emotion_id=emotion_id,
        take_idx=take_idx,
        duration_s=period_s,
        body_pose=body_pose,
        head_rel=head_rel,
        foot_lift=foot_lift,
        beak=beak,
    )


def generate_raw_library(seed: int = 42, takes_per_emotion: int = S0_TAKES_PER_EMOTION) -> list[RawTake]:
    """Generate all 21 x 4 = 84 procedural takes."""
    rng = np.random.default_rng(seed)
    takes: list[RawTake] = []
    for eid, spec in enumerate(EMOTION_SPECS):
        for tid in range(takes_per_emotion):
            takes.append(generate_raw_take(spec, eid, tid, rng))
    return takes
