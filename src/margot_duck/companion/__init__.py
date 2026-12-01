"""Autonomous companion brain, Tamagotchi vitals, and dual sim/hardware dispatchers."""

from margot_duck.companion.agent import (
    CompanionAgent,
    CompanionDispatcher,
    RobotdDispatcher,
    run_robotd_companion_loop,
)
from margot_duck.companion.brain import (
    EMOTION_SYNONYMS,
    TRICK_PATTERNS,
    CompanionDirector,
    LLMDirector,
    RuleBasedDirector,
)
from margot_duck.companion.state import (
    CompanionDirective,
    CompanionVitals,
    PerceptionFrame,
    QuackStyle,
    clamp_twist,
)

__all__ = [
    "CompanionAgent",
    "CompanionDirective",
    "CompanionDirector",
    "CompanionDispatcher",
    "CompanionVitals",
    "EMOTION_SYNONYMS",
    "LLMDirector",
    "PerceptionFrame",
    "QuackStyle",
    "RobotdDispatcher",
    "RuleBasedDirector",
    "TRICK_PATTERNS",
    "clamp_twist",
    "run_robotd_companion_loop",
]
