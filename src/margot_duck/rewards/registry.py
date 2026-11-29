"""Composable reward registry with static & runtime penalty-sign guards.

Inspired by:
  - PyTorch TorchRL MicroDuck cookbook ("tasks as data, rewards as a registry")
  - pollen-robotics/microduck_rl AGENTS.md ("Sign convention bit four envs:
    every Episode_Reward/<penalty> MUST be <= 0")
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

RewardKind = Literal["reward", "penalty", "potential"]


class PenaltySignError(ValueError):
    """Raised when a reward/penalty weight violates its sign invariant."""


@dataclass
class RewardFeatures:
    """All physical quantities extracted once per 50 Hz control step."""

    # Body kinematics
    trunk_pos: np.ndarray  # (3,) world xyz
    trunk_quat: np.ndarray  # (4,) world wxyz
    trunk_rpy: tuple[float, float, float]
    lin_vel_body: np.ndarray  # (3,) body-frame linear velocity [vx, vy, vz]
    ang_vel_body: np.ndarray  # (3,) body-frame angular velocity [wx, wy, wz]
    projected_gravity: np.ndarray  # (3,) unit gravity in body frame (upright ~ [0, 0, -1])
    prev_upright_cos: float  # previous -projected_gravity[2] for potential shaping

    # Joint & actuator state (14D)
    joint_pos: np.ndarray  # encoder joint positions
    joint_vel: np.ndarray  # encoder joint velocities
    action: np.ndarray  # current policy action
    prev_action: np.ndarray  # previous policy action
    applied_torque: np.ndarray  # BAM applied torques (Nm)

    # Contacts & foot kinematics (index 0 = left, 1 = right)
    foot_contacts: np.ndarray  # (2,) bool
    foot_air_time: np.ndarray  # (2,) seconds in air
    foot_just_landed: np.ndarray  # (2,) bool
    foot_last_air_time: np.ndarray  # (2,) seconds of air time before touchdown
    foot_heights: np.ndarray  # (2,) meters above floor
    foot_xy_speeds: np.ndarray  # (2,) planar slip speed (m/s)
    impact_accel_z: float  # peak |a_z| over substeps (m/s^2)
    self_collision_count: int

    # Commands & timing
    twist_cmd: np.ndarray  # (3,) [vx, vy, vyaw]
    head_cmd: np.ndarray  # (4,) deltas from DEFAULT_POSE
    body_cmd: np.ndarray  # (6,) [x, y, z, roll, pitch, yaw]
    sim_time: float
    step_dt: float
    slew_progress: float = 0.0  # slewed transition state in [0, 1] (no-jackpot ramp)
    extra: dict[str, Any] = field(default_factory=dict)


RewardFn = Callable[[RewardFeatures, dict[str, Any]], float]


@dataclass(frozen=True)
class RewardTermSpec:
    name: str
    kind: RewardKind
    fn: RewardFn
    description: str
    default_params: dict[str, Any] = field(default_factory=dict)


_REGISTRY: dict[str, RewardTermSpec] = {}


def register_reward(
    name: str,
    *,
    kind: RewardKind = "reward",
    description: str = "",
    **default_params: Any,
) -> Callable[[RewardFn], RewardFn]:
    """Decorator registering a named reward/penalty/potential term."""

    def decorator(fn: RewardFn) -> RewardFn:
        if name in _REGISTRY:
            raise ValueError(f"Reward term '{name}' is already registered")
        _REGISTRY[name] = RewardTermSpec(
            name=name,
            kind=kind,
            fn=fn,
            description=description or (fn.__doc__ or "").strip().splitlines()[0],
            default_params=dict(default_params),
        )
        return fn

    return decorator


def get_reward_term(name: str) -> RewardTermSpec:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown reward term '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_reward_terms() -> list[RewardTermSpec]:
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def validate_reward_weights(weights: dict[str, float]) -> None:
    """Enforce static sign invariants before training starts."""
    for name, w in weights.items():
        spec = get_reward_term(name)
        if spec.kind == "penalty" and w > 0.0:
            raise PenaltySignError(
                f"Penalty term '{name}' has POSITIVE weight {w:+.4f}. "
                "All penalty functions return cost >= 0 and MUST carry weight <= 0."
            )
        if spec.kind == "reward" and w < 0.0:
            raise PenaltySignError(
                f"Reward term '{name}' has NEGATIVE weight {w:+.4f}. "
                "Positive reward terms MUST carry weight >= 0 (register a penalty term instead)."
            )


def compute_rewards(
    features: RewardFeatures,
    weights: dict[str, float],
    params: dict[str, dict[str, Any]] | None = None,
    *,
    strict_sign_check: bool = True,
) -> tuple[float, dict[str, float]]:
    """Evaluate every active reward term and return `(total_reward, per_term_weighted)`."""
    total = 0.0
    breakdown: dict[str, float] = {}
    params = params or {}

    for name, weight in weights.items():
        if weight == 0.0:
            continue
        spec = get_reward_term(name)
        merged_params = {**spec.default_params, **params.get(name, {})}
        raw = float(spec.fn(features, merged_params))
        if not np.isfinite(raw):
            raise ValueError(f"Reward term '{name}' produced non-finite value {raw}")
        weighted = weight * raw
        if strict_sign_check:
            if spec.kind == "penalty" and weighted > 1e-9:
                raise PenaltySignError(
                    f"Runtime sign violation: penalty '{name}' produced weighted={weighted:+.6f} > 0 "
                    f"(weight={weight}, raw={raw})"
                )
            if spec.kind == "reward" and weighted < -1e-9:
                raise PenaltySignError(
                    f"Runtime sign violation: reward '{name}' produced weighted={weighted:+.6f} < 0 "
                    f"(weight={weight}, raw={raw})"
                )
        breakdown[name] = weighted
        total += weighted

    return total, breakdown
