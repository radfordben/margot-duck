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
from margot_duck.companion.tof_nav import (
    DEFAULT_TOF_NAV_ONNX,
    CliffStatus,
    LearnedToFNavigator,
    ToFNavEvalSummary,
    detect_tof_cliff,
    evaluate_tof_navigator,
    render_tof_nav_rollout,
)

__all__ = [
    "CliffStatus",
    "CompanionAgent",
    "CompanionDirective",
    "CompanionDirector",
    "CompanionDispatcher",
    "CompanionVitals",
    "DEFAULT_TOF_NAV_ONNX",
    "EMOTION_SYNONYMS",
    "LLMDirector",
    "LearnedToFNavigator",
    "PerceptionFrame",
    "QuackStyle",
    "RobotdDispatcher",
    "RuleBasedDirector",
    "TRICK_PATTERNS",
    "ToFNavEvalSummary",
    "clamp_twist",
    "detect_tof_cliff",
    "evaluate_tof_navigator",
    "render_tof_nav_rollout",
    "run_robotd_companion_loop",
]
