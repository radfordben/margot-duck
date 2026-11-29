"""Real hardware & duck-sim bridge for Pollen Robotics MicroDuck (`robotd` JSON-RPC + SSH deploy)."""

from margot_duck.hardware.robotd_client import (
    DEFAULT_ROBOTD_SOCK,
    DEFAULT_SIM_SOCK,
    RobotdClient,
    SafetyEnvelopeError,
    deploy_policy_ssh,
    validate_velocity_envelope,
)

__all__ = [
    "DEFAULT_ROBOTD_SOCK",
    "DEFAULT_SIM_SOCK",
    "RobotdClient",
    "SafetyEnvelopeError",
    "deploy_policy_ssh",
    "validate_velocity_envelope",
]
