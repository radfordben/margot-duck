"""Bilateral symmetry mirror-loss PPO for symmetric MicroDuck skills.

Mirrors `PpoWithSymmetryCfg` in `pollen-robotics/microduck_rl/src/mjlab_microduck/tasks/symmetry.py`:
adds `mirror_loss_coeff * MSE(pi(mirror_obs(obs)), mirror_action(pi(obs)))` to each PPO minibatch.
Never enable for asymmetric skills (e.g., `one_leg` or single-foot kicks).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO

from margot_duck.contract import JOINT_SYM_PERM, JOINT_SYM_SIGN, OBS_SYM_PERM, OBS_SYM_SIGN


class SymmetricPPO(PPO):
    """SB3 PPO with bilateral left-right policy mirror regularization."""

    def __init__(self, *args: Any, mirror_loss_coeff: float = 0.25, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mirror_loss_coeff = float(mirror_loss_coeff)
        self._obs_perm = torch.tensor(OBS_SYM_PERM, dtype=torch.long, device=self.device)
        self._obs_sign = torch.tensor(OBS_SYM_SIGN, dtype=torch.float32, device=self.device)
        self._act_perm = torch.tensor(JOINT_SYM_PERM, dtype=torch.long, device=self.device)
        self._act_sign = torch.tensor(JOINT_SYM_SIGN, dtype=torch.float32, device=self.device)

    def _mirror_obs_tensor(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self._obs_perm] * self._obs_sign

    def _mirror_act_tensor(self, act: torch.Tensor) -> torch.Tensor:
        return act[:, self._act_perm] * self._act_sign

    def train(self) -> None:
        """Standard SB3 PPO update augmented with exact bilateral mirror loss."""
        if self.mirror_loss_coeff <= 0.0:
            super().train()
            return

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = (
            self.clip_range_vf(self._current_progress_remaining)
            if self.clip_range_vf is not None
            else None
        )

        entropy_losses, pg_losses, value_losses, mirror_losses, clip_fractions = [], [], [], [], []
        continue_training = True

        for _epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())

                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                # Bilateral mirror consistency loss on deterministic actor means
                obs_t = rollout_data.observations
                mean_act = self.policy.get_distribution(obs_t).distribution.mean
                mir_obs = self._mirror_obs_tensor(obs_t)
                mir_mean_act = self.policy.get_distribution(mir_obs).distribution.mean
                target_mir = self._mirror_act_tensor(mean_act.detach())
                mirror_loss = F.mse_loss(mir_mean_act, target_mir)
                mirror_losses.append(mirror_loss.item())

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.mirror_loss_coeff * mirror_loss
                )

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl)

                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    continue_training = False
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        self.logger.record("train/entropy_loss", float(np.mean(entropy_losses)))
        self.logger.record("train/policy_gradient_loss", float(np.mean(pg_losses)))
        self.logger.record("train/value_loss", float(np.mean(value_losses)))
        self.logger.record("train/mirror_loss", float(np.mean(mirror_losses)))
        self.logger.record("train/clip_fraction", float(np.mean(clip_fractions)))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
