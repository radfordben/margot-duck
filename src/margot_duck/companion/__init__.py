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
from margot_duck.companion.vision import (
    DetectionBox,
    PollenVisionDetector,
    arbitrate_duck_over_person,
    decode_single_class_yolo,
    follow_twist_from_detection,
    pull_official_detectors,
)
from margot_duck.companion.voice import (
    DEFAULT_VOICE_SEED,
    DuckVoicePersonality,
    PollenQuackSynth,
)

__all__ = [
    "CliffStatus",
    "CompanionAgent",
    "CompanionDirective",
    "CompanionDirector",
    "CompanionDispatcher",
    "CompanionVitals",
    "DEFAULT_TOF_NAV_ONNX",
    "DEFAULT_VOICE_SEED",
    "DetectionBox",
    "DuckVoicePersonality",
    "EMOTION_SYNONYMS",
    "LLMDirector",
    "LearnedToFNavigator",
    "PerceptionFrame",
    "PollenQuackSynth",
    "PollenVisionDetector",
    "QuackStyle",
    "RobotdDispatcher",
    "RuleBasedDirector",
    "TRICK_PATTERNS",
    "ToFNavEvalSummary",
    "arbitrate_duck_over_person",
    "clamp_twist",
    "decode_single_class_yolo",
    "detect_tof_cliff",
    "evaluate_tof_navigator",
    "follow_twist_from_detection",
    "pull_official_detectors",
    "render_tof_nav_rollout",
    "run_robotd_companion_loop",
]
