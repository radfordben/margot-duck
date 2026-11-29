"""Declarative SkillSpec registry and built-in MicroDuck skill catalog."""

from margot_duck.skills import builtins as _builtins  # noqa: F401
from margot_duck.skills.base import (
    CommandProfile,
    SkillSpec,
    get_skill,
    list_skills,
    register_skill,
)
from margot_duck.skills.scaffold import scaffold_skill

try:
    from margot_duck.skills import custom as _custom  # noqa: F401
except ImportError:
    pass

__all__ = [
    "CommandProfile",
    "SkillSpec",
    "get_skill",
    "list_skills",
    "register_skill",
    "scaffold_skill",
]
