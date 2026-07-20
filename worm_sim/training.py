"""Recurrent PPO training utilities for the worm."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .environment import FoodSeekingEnvironment
from .torch_brain import TorchWormBrain


@dataclass
class EpisodeRollout:
    observations: list[Tensor]
    actions: list[Tensor]
    old_log_probs: list[Tensor]
    values: list[Tensor]
    rewards: list[float]
    returns: Tensor | None = None
    advantages: Tensor | None = None

    @classmethod
    def empty(cls) -> "EpisodeRollout":
        return cls([], [], [], [], [])


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    value_coefficient: float = 0.50
    entropy_coefficient: float = 0.01
    learning_rate: float = 3e-4
    update_epochs: int = 4
    max_grad_norm: float = 0.5


class PPOTrainer:
    def __init__(self, model: TorchWormBrain, config: PPOConfig | None = None, device: str = "cpu") -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)

    @torch.no_grad()
    def collect_episode(self, environment: FoodSeekingEnvironment) -> EpisodeRollout:
        episode = EpisodeRollout.empty()
        observation = environment.reset()
        state = None

        while True:
            observation_tensor = torch.tensor(observation, dtype=torch.float32, device=self.device)
            action, log_prob, value, state = self.model.sample_action(observation_tensor, state)
            next_observation, reward, done, _ = environment.step(action.squeeze(0).cpu().tolist())
            episode.observations.append(observation_tensor.detach())
            episode.actions.append(action.squeeze(0).detach())
            episode.old_log_probs.append(log_prob.squeeze(0).detach())
            episode.values.append(value.squeeze(0).detach())
            episode.rewards.append(float(reward))
            observation = next_observation
            if done:
                break

        values = torch.stack(episode.values)
        rewards = torch.tensor(episode.rewards, dtype=torch.float32, device=self.device)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.tensor(0.0, device=self.device)
        for index in range(len(rewards) - 1, -1, -1):
            next_value = values[index + 1] if index + 1 < len(values) else torch.tensor(0.0, device=self.device)
            delta = rewards[index] + self.config.gamma * next_value - values[index]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * last_gae
            advantages[index] = last_gae
        episode.advantages = advantages.detach()
        episode.returns = (advantages + values).detach()
        return episode

    def _evaluate_episode(self, episode: EpisodeRollout) -> tuple[Tensor, Tensor, Tensor]:
        state = None
        log_probs: list[Tensor] = []
        entropies: list[Tensor] = []
        values: list[Tensor] = []
        for observation, action in zip(episode.observations, episode.actions):
            mean, value, state = self.model.step(observation, state)
            log_prob, entropy = self.model.evaluate_action(mean, action.unsqueeze(0))
            log_probs.append(log_prob.squeeze(0))
            entropies.append(entropy.squeeze(0))
            values.append(value.squeeze(0))
        return torch.stack(log_probs), torch.stack(entropies), torch.stack(values)

    def update(self, episodes: list[EpisodeRollout]) -> dict[str, float]:
        if not episodes:
            raise ValueError("At least one episode is required")
        all_advantages = torch.cat([episode.advantages for episode in episodes if episode.advantages is not None])
        normalized_advantages = (all_advantages - all_advantages.mean()) / (all_advantages.std() + 1e-8)
        metrics: dict[str, float] = {}

        for _ in range(self.config.update_epochs):
            policy_terms: list[Tensor] = []
            value_terms: list[Tensor] = []
            entropy_terms: list[Tensor] = []
            offset = 0
            for episode in episodes:
                new_log_probs, entropies, values = self._evaluate_episode(episode)
                length = len(episode.rewards)
                advantages = normalized_advantages[offset : offset + length]
                offset += length
                old_log_probs = torch.stack(episode.old_log_probs)
                ratio = (new_log_probs - old_log_probs).exp()
                unclipped = ratio * advantages
                clipped = ratio.clamp(1.0 - self.config.clip_range, 1.0 + self.config.clip_range) * advantages
                policy_terms.append(-torch.minimum(unclipped, clipped).mean())
                value_terms.append((values - episode.returns).square().mean())
                entropy_terms.append(entropies.mean())

            policy_loss = torch.stack(policy_terms).mean()
            value_loss = torch.stack(value_terms).mean()
            entropy = torch.stack(entropy_terms).mean()
            loss = policy_loss + self.config.value_coefficient * value_loss - self.config.entropy_coefficient * entropy
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            metrics = {
                "loss": float(loss.detach().cpu()),
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy.detach().cpu()),
            }
        return metrics

    def save_checkpoint(self, path: str, epoch: int, metrics: dict[str, float]) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics": metrics,
                "neuron_count": self.model.neuron_count,
            },
            path,
        )
