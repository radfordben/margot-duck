"""margot-duck: Complete training, evaluation, studio, and deployment environment
for the Pollen Robotics MicroDuck bipedal robot.
"""

__version__ = "2.0.0"

from margot_duck.contract import (
    ACTION_DIM,
    CTRL_DT,
    CTRL_HZ,
    DECIMATION,
    DEFAULT_POSE,
    JOINT_NAMES,
    OBS_DIM,
    PHYSICS_DT,
)

__all__ = [
    "__version__",
    "ACTION_DIM",
    "CTRL_DT",
    "CTRL_HZ",
    "DECIMATION",
    "DEFAULT_POSE",
    "JOINT_NAMES",
    "OBS_DIM",
    "PHYSICS_DT",
]
