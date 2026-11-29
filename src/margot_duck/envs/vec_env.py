"""Vectorized environment builder with VecNormalize for SB3 PPO training."""

from __future__ import annotations

from typing import Any

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from margot_duck.envs.skill_env import MicroDuckSkillEnv
from margot_duck.skills.base import SkillSpec


def make_skill_vec_env(
    skill: str | SkillSpec,
    *,
    num_envs: int = 4,
    seed: int = 42,
    backlash: bool = False,
    use_bam: bool = True,
    dr_preset: str | None = None,
    reward_weight_overrides: dict[str, float] | None = None,
    normalize_obs: bool = True,
    normalize_reward: bool = True,
    norm_obs_clip: float = 10.0,
    subproc_threshold: int = 2,
    **env_kwargs: Any,
) -> VecNormalize:
    """Create a vectorized & observation-normalized MicroDuckSkillEnv stack."""

    def _make_one(rank: int):
        def _init():
            env = MicroDuckSkillEnv(
                skill=skill,
                backlash=backlash,
                use_bam=use_bam,
                dr_preset=dr_preset,
                reward_weight_overrides=reward_weight_overrides,
                **env_kwargs,
            )
            env.reset(seed=seed + rank * 1000)
            return Monitor(env)

        return _init

    fns = [_make_one(i) for i in range(max(1, num_envs))]
    if num_envs > subproc_threshold:
        vec = SubprocVecEnv(fns, start_method="forkserver")
    else:
        vec = DummyVecEnv(fns)

    return VecNormalize(
        vec,
        norm_obs=normalize_obs,
        norm_reward=normalize_reward,
        clip_obs=norm_obs_clip,
        gamma=0.99,
    )
