"""Shared message definitions between MargotDuck MuJoCo Studio sim and viewer plugins."""

from __future__ import annotations

import dataclasses

from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SkillCommand(messages.Event):
    """UI -> sim: hot-swap the active ONNX skill bundle by name."""

    skill_name: str


@dataclasses.dataclass(frozen=True)
class TeleopConfig(messages.Snapshot):
    """UI -> sim: velocity command, S0 emotion, backlash toggle, and LiPo voltage."""

    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    emotion: str = "neutral"
    backlash: bool = True
    vin: float = 7.4


@dataclasses.dataclass(frozen=True)
class SimActionEvent(messages.Event):
    """UI -> sim: discrete reset, forced spawn, or external shove disturbance."""

    kind: str


@dataclasses.dataclass(frozen=True)
class MargotTelemetry(messages.Snapshot):
    """sim -> UI: latest-wins 50 Hz BAM M6 telemetry and catalog listing."""

    active_skill: str = "s0-colab"
    is_s0: bool = True
    emotion: str = "neutral"
    s0_gate: float = 1.0
    backlash: bool = True
    vin: float = 7.4
    vin_eff: float = 7.4
    sim_time: float = 0.0
    trunk_z: float = 0.145
    tilt_deg: float = 0.0
    vx: float = 0.0
    peak_torque_nm: float = 0.0
    available_skills: tuple[str, ...] = ()
    available_emotions: tuple[str, ...] = ()
    status_note: str = "Ready"
