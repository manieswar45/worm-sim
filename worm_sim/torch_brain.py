"""PyTorch version of the 300-neuron recurrent worm brain."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TorchWormBrain(nn.Module):
    """A recurrent actor-critic sharing exactly 300 hidden neurons."""

    INPUT_SIZE = 26
    HIDDEN_SIZES = (96, 128, 76)
    NEURON_COUNT = sum(HIDDEN_SIZES)

    def __init__(self, output_size: int = 2) -> None:
        super().__init__()
        if output_size < 1:
            raise ValueError("output_size must be positive")
        self.output_size = output_size
        self.feedforward = nn.ModuleList()
        self.recurrent = nn.ModuleList()
        self.biases = nn.ParameterList()
        previous_size = self.INPUT_SIZE
        for layer_size in self.HIDDEN_SIZES:
            self.feedforward.append(nn.Linear(previous_size, layer_size))
            self.recurrent.append(nn.Linear(layer_size, layer_size, bias=False))
            self.biases.append(nn.Parameter(torch.zeros(layer_size)))
            previous_size = layer_size
        self.actor = nn.Linear(previous_size, output_size)
        self.critic = nn.Linear(previous_size, 1)
        self.log_std = nn.Parameter(torch.full((output_size,), -0.7))

    @property
    def neuron_count(self) -> int:
        return self.NEURON_COUNT

    def initial_state(self, batch_size: int = 1, device: torch.device | None = None) -> tuple[Tensor, ...]:
        return tuple(torch.zeros(batch_size, size, device=device) for size in self.HIDDEN_SIZES)

    def step(self, observation: Tensor, state: tuple[Tensor, ...] | None = None) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)
        if observation.shape[-1] != self.INPUT_SIZE:
            raise ValueError(f"Expected {self.INPUT_SIZE} inputs")
        if state is None:
            state = self.initial_state(observation.shape[0], observation.device)

        values = observation.clamp(-1.0, 1.0)
        next_state = []
        for feedforward, recurrent, bias, previous_state in zip(
            self.feedforward, self.recurrent, self.biases, state
        ):
            current = torch.tanh(feedforward(values) + recurrent(previous_state) + bias)
            next_state.append(current)
            values = current
        return self.actor(values), self.critic(values).squeeze(-1), tuple(next_state)

    def _distribution(self, mean: Tensor) -> torch.distributions.Normal:
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def _squashed_log_prob(self, distribution: torch.distributions.Normal, action: Tensor) -> Tensor:
        safe_action = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        raw_action = torch.atanh(safe_action)
        correction = torch.log(1.0 - safe_action.square() + 1e-6)
        return (distribution.log_prob(raw_action) - correction).sum(dim=-1)

    def sample_action(
        self,
        observation: Tensor,
        state: tuple[Tensor, ...] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, ...]]:
        mean, value, next_state = self.step(observation, state)
        distribution = self._distribution(mean)
        raw_action = distribution.sample()
        action = torch.tanh(raw_action)
        log_prob = (distribution.log_prob(raw_action) - torch.log(1.0 - action.square() + 1e-6)).sum(dim=-1)
        return action, log_prob, value, next_state

    def evaluate_action(self, mean: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        distribution = self._distribution(mean)
        log_prob = self._squashed_log_prob(distribution, action)
        entropy = distribution.entropy().sum(dim=-1)
        return log_prob, entropy
