"""Training algorithms (PPO + bilateral symmetry) and GPU/mjlab/Arena bridges."""

from margot_duck.training.mjlab_bridge import (
    arena_commands,
    generate_mjlab_task_stub,
    hf_jobs_train_command,
    isaac_lab_commands,
)
from margot_duck.training.ppo_trainer import TrainConfig, TrainResult, train_skill
from margot_duck.training.symmetry import SymmetricPPO

__all__ = [
    "SymmetricPPO",
    "TrainConfig",
    "TrainResult",
    "arena_commands",
    "generate_mjlab_task_stub",
    "hf_jobs_train_command",
    "isaac_lab_commands",
    "train_skill",
]
