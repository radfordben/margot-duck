"""Training algorithms (PPO + bilateral symmetry) and Google Colab / mjlab / Arena bridges."""

from margot_duck.training.mjlab_bridge import (
    COLAB_NOTEBOOK_URL,
    arena_commands,
    colab_cli_command,
    colab_notebook_url,
    generate_mjlab_task_stub,
    isaac_lab_commands,
    mjlab_train_command,
)
from margot_duck.training.ppo_trainer import TrainConfig, TrainResult, train_skill
from margot_duck.training.symmetry import SymmetricPPO

__all__ = [
    "COLAB_NOTEBOOK_URL",
    "SymmetricPPO",
    "TrainConfig",
    "TrainResult",
    "arena_commands",
    "colab_cli_command",
    "colab_notebook_url",
    "generate_mjlab_task_stub",
    "isaac_lab_commands",
    "mjlab_train_command",
    "train_skill",
]
