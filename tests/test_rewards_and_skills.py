"""Tests for the reward registry, PenaltySignGuard, all built-in skills, and scaffolding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from margot_duck.contract import ACTION_DIM, DEFAULT_POSE, OBS_DIM, get_robot_assets_dir
from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.rewards.registry import (
    PenaltySignError,
    RewardFeatures,
    compute_rewards,
    list_reward_terms,
    validate_reward_weights,
)
from margot_duck.skills.base import SkillSpec, list_skills
from margot_duck.skills.scaffold import scaffold_skill

HAS_UPSTREAM = (get_robot_assets_dir() / "robot_walk.xml").exists()


def _dummy_features(vx: float = 0.0, cmd_vx: float = 0.3) -> RewardFeatures:
    return RewardFeatures(
        trunk_pos=np.array([0.0, 0.0, 0.145], dtype=np.float32),
        trunk_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        trunk_rpy=(0.0, 0.0, 0.0),
        lin_vel_body=np.array([vx, 0.0, 0.0], dtype=np.float32),
        ang_vel_body=np.zeros(3, dtype=np.float32),
        projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        prev_upright_cos=1.0,
        joint_pos=DEFAULT_POSE.copy(),
        joint_vel=np.zeros(14, dtype=np.float32),
        action=np.zeros(14, dtype=np.float32),
        prev_action=np.zeros(14, dtype=np.float32),
        applied_torque=np.full(14, 0.1, dtype=np.float32),
        foot_contacts=np.array([True, True], dtype=bool),
        foot_air_time=np.zeros(2, dtype=np.float32),
        foot_just_landed=np.array([False, False], dtype=bool),
        foot_last_air_time=np.zeros(2, dtype=np.float32),
        foot_heights=np.zeros(2, dtype=np.float32),
        foot_xy_speeds=np.zeros(2, dtype=np.float32),
        impact_accel_z=5.0,
        self_collision_count=0,
        twist_cmd=np.array([cmd_vx, 0.0, 0.0], dtype=np.float32),
        head_cmd=np.zeros(4, dtype=np.float32),
        body_cmd=np.zeros(6, dtype=np.float32),
        sim_time=1.0,
        step_dt=0.02,
        slew_progress=0.0,
    )


def test_penalty_sign_guard_catches_flipped_signs() -> None:
    with pytest.raises(PenaltySignError):
        validate_reward_weights({"action_rate_l2": +0.5})

    with pytest.raises(PenaltySignError):
        validate_reward_weights({"upright": -1.0})

    with pytest.raises(PenaltySignError):
        SkillSpec(name="bad_skill", title="Bad", description="Bad", reward_weights={"torque_l2": 0.2})


def test_motion_gated_walk_penalizes_standing_still() -> None:
    r_frozen, _ = compute_rewards(_dummy_features(vx=0.0, cmd_vx=0.3), {"track_lin_vel_motion_gated": 1.0})
    r_moving, _ = compute_rewards(_dummy_features(vx=0.28, cmd_vx=0.3), {"track_lin_vel_motion_gated": 1.0})
    assert r_moving > r_frozen * 3.0


def test_all_registered_skills_pass_sign_guard() -> None:
    skills = list_skills()
    assert len(skills) >= 10
    assert len(list_reward_terms()) >= 20
    for s in skills:
        validate_reward_weights(s.reward_weights)


@pytest.mark.upstream
@pytest.mark.skipif(not HAS_UPSTREAM, reason="Run ./scripts/setup.sh to fetch upstream MJCFs")
@pytest.mark.parametrize("skill_name", [s.name for s in list_skills()])
def test_all_builtin_skills_step_nan_free(skill_name: str) -> None:
    env = MicroDuckSkillEnv(skill=skill_name, use_bam=True, dr_preset="light")
    obs, info = env.reset(seed=7)
    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))
    for _ in range(10):
        obs, rew, term, trunc, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        assert obs.shape == (OBS_DIM,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(rew)
        assert not info["nan_detected"]
        if term or trunc:
            obs, _ = env.reset(seed=8)
    env.close()


def test_scaffold_skill_generates_files(tmp_path: Path) -> None:
    created = scaffold_skill("happy_spin", description="Spin around happily", output_root=tmp_path)
    assert len(created) == 2
    for f in created:
        assert f.exists()
    assert "happy_spin" in created[0].read_text()
