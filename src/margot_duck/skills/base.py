"""Declarative SkillSpec dataclass and global skill registry.

Every trainable MicroDuck behavior is pure data:
  - model_variant (walk, groundcontact, walk_backlash, etc.)
  - command sampling profile (constant zero, omnidirectional walk, sprint, sit/stand flag)
  - spawn modes (standing, sitting, face_down, face_up)
  - reward weights & term parameter overrides (validated by PenaltySignGuard!)
  - termination conditions
  - Schema-2 policy manifest metadata (kind, slot, duration_s, unwind_s, entry_pose)
  - Recommended upstream mjlab task ID for GPU sim2real promotion
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from margot_duck.contract import (
    ANG_VEL_Z_RANGE,
    LIN_VEL_X_RANGE,
    LIN_VEL_Y_RANGE,
    ModelVariant,
)
from margot_duck.rewards.registry import validate_reward_weights

SpawnMode = Literal["standing", "sitting", "face_down", "face_up"]
CommandMode = Literal["zero", "velocity", "velstand", "sprint", "posture_flag", "body_pose"]
ManifestKind = Literal["perpetual", "episodic", "scripted"]


@dataclass(frozen=True)
class CommandProfile:
    mode: CommandMode = "zero"
    lin_vel_x: tuple[float, float] = LIN_VEL_X_RANGE
    lin_vel_y: tuple[float, float] = LIN_VEL_Y_RANGE
    ang_vel_z: tuple[float, float] = ANG_VEL_Z_RANGE
    standing_prob: float = 0.0
    turn_in_place_prob: float = 0.15
    resample_s: tuple[float, float] = (3.0, 6.0)
    sample_head_pose: bool = False
    sample_body_pose: bool = False


@dataclass(frozen=True)
class SkillSpec:
    name: str
    title: str
    description: str
    model_variant: ModelVariant = "walk"
    command_profile: CommandProfile = field(default_factory=CommandProfile)
    spawn_modes: tuple[SpawnMode, ...] = ("standing",)
    reward_weights: dict[str, float] = field(default_factory=dict)
    reward_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    episode_seconds: float = 10.0
    terminate_on_fall: bool = True
    fall_tilt_deg: float = 65.0
    min_trunk_z: float = 0.065
    action_scale: float = 1.0
    use_symmetry: bool = False
    dr_preset: Literal["none", "light", "sim2real"] = "sim2real"

    # Official Schema-2 manifest & deployment metadata
    manifest_kind: ManifestKind = "episodic"
    manifest_slot: str | None = None
    manifest_entry_pose: Literal["standing", "seated"] = "standing"
    manifest_duration_s: float | None = None
    manifest_unwind_s: float | None = None
    manifest_chain: bool = False
    mjlab_task_id: str = "Mjlab-Velocity-Flat-Backlash-MicroDuck"

    def __post_init__(self) -> None:
        validate_reward_weights(self.reward_weights)


_SKILLS: dict[str, SkillSpec] = {}


def register_skill(spec: SkillSpec) -> SkillSpec:
    if spec.name in _SKILLS:
        raise ValueError(f"Skill '{spec.name}' is already registered")
    validate_reward_weights(spec.reward_weights)
    _SKILLS[spec.name] = spec
    return spec


def get_skill(name: str) -> SkillSpec:
    if name not in _SKILLS:
        raise KeyError(f"Unknown skill '{name}'. Available: {sorted(_SKILLS)}")
    return _SKILLS[name]


def list_skills() -> list[SkillSpec]:
    return [_SKILLS[k] for k in sorted(_SKILLS)]
