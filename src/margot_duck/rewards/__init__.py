"""Declarative reward registry with automated penalty-sign enforcement."""

# Register all built-in terms on package import
from margot_duck.rewards import terms as _terms  # noqa: F401
from margot_duck.rewards.registry import (
    PenaltySignError,
    RewardFeatures,
    RewardTermSpec,
    compute_rewards,
    get_reward_term,
    list_reward_terms,
    register_reward,
    validate_reward_weights,
)

__all__ = [
    "PenaltySignError",
    "RewardFeatures",
    "RewardTermSpec",
    "compute_rewards",
    "get_reward_term",
    "list_reward_terms",
    "register_reward",
    "validate_reward_weights",
]
