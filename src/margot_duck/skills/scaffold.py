"""Scaffold a brand-new MicroDuck skill (local skill module + test + mjlab GPU stub)."""

from __future__ import annotations

import re
from pathlib import Path

from margot_duck.contract import REPO_ROOT


def scaffold_skill(
    name: str,
    *,
    description: str = "Custom MicroDuck skill",
    kind: str = "episodic",
    duration_s: float = 4.0,
    output_root: Path | None = None,
) -> list[Path]:
    """Generate a ready-to-edit custom skill module and unit test."""
    slug = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Invalid skill name: {name!r}")

    root = output_root or REPO_ROOT
    custom_dir = root / "src" / "margot_duck" / "skills" / "custom"
    tests_dir = root / "tests"
    custom_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    init_file = custom_dir / "__init__.py"
    if not init_file.exists():
        init_file.write_text('"""User-authored custom MicroDuck skills."""\n')

    skill_file = custom_dir / f"{slug}.py"
    test_file = tests_dir / f"test_skill_{slug}.py"

    duration_line = f"manifest_duration_s={duration_s}," if kind == "episodic" else "manifest_unwind_s=1.5,"

    skill_code = f'''"""Custom MicroDuck skill: {slug}.

Train locally:
    uv run margot train {slug} --steps 200000 --envs 4 --run-name {slug}-v1

Export & verify:
    uv run margot export runs/{slug}-v1
    uv run margot eval runs/{slug}-v1/policy.onnx --suite quick
    uv run margot render runs/{slug}-v1/policy.onnx --out renders/{slug}-v1
"""

from __future__ import annotations

import math
from typing import Any

from margot_duck.rewards.registry import RewardFeatures, register_reward
from margot_duck.skills.base import CommandProfile, SkillSpec, register_skill


@register_reward(
    "{slug}_objective",
    kind="reward",
    description="Primary task objective for {slug}",
    std=0.2,
)
def {slug}_objective(f: RewardFeatures, p: dict[str, Any]) -> float:
    # Customize this reward term using physical quantities from RewardFeatures.
    # Remember: return >= 0.0 for kind="reward", cost >= 0.0 for kind="penalty".
    planted = 1.0 if (f.foot_contacts[0] and f.foot_contacts[1]) else 0.2
    err = float(f.trunk_rpy[1])
    return planted * math.exp(-(err * err) / (p["std"] ** 2))


register_skill(
    SkillSpec(
        name="{slug}",
        title="{slug.replace('_', ' ').title()}",
        description="{description}",
        model_variant="walk",
        command_profile=CommandProfile(mode="zero"),
        reward_weights={{
            "{slug}_objective": 3.0,
            "upright": 2.0,
            "trunk_height": 1.0,
            "alive": 0.5,
            "action_rate_l2": -0.2,
            "torque_l2": -0.1,
            "impact_accel_z": -0.3,
        }},
        episode_seconds={duration_s if kind == "episodic" else 8.0},
        use_symmetry=False,
        dr_preset="light",
        manifest_kind="{kind}",
        {duration_line}
        manifest_entry_pose="standing",
    )
)
'''
    skill_file.write_text(skill_code)

    # Ensure custom skill is imported automatically when skills package loads
    import_line = f"from margot_duck.skills.custom import {slug} as _{slug}  # noqa: F401\n"
    init_text = init_file.read_text()
    if import_line not in init_text:
        init_file.write_text(init_text + import_line)

    test_code = f'''"""Contract & physics smoke test for custom skill '{slug}'."""

from margot_duck.skills.custom import {slug} as _mod  # noqa: F401
from margot_duck.skills.base import get_skill
from margot_duck.rewards.registry import validate_reward_weights


def test_{slug}_skill_spec_valid() -> None:
    spec = get_skill("{slug}")
    assert spec.name == "{slug}"
    validate_reward_weights(spec.reward_weights)
'''
    test_file.write_text(test_code)
    return [skill_file, test_file]
