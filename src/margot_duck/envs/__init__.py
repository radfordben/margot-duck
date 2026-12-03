"""Gymnasium environments for MicroDuck skills and hierarchical ToF obstacle navigation."""

from typing import Any

from margot_duck.envs.obstacle_nav_env import MicroDuckObstacleNavEnv, ObstacleNavConfig
from margot_duck.envs.skill_env import MicroDuckSkillEnv

__all__ = [
    "MicroDuckObstacleNavEnv",
    "MicroDuckSkillEnv",
    "ObstacleNavConfig",
    "make_skill_vec_env",
]


def __getattr__(name: str) -> Any:
    if name == "make_skill_vec_env":
        from margot_duck.envs.vec_env import make_skill_vec_env

        return make_skill_vec_env
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
