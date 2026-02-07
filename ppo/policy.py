from __future__ import annotations

from typing import Tuple

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical, Normal


def _build_mlp(input_dim: int, hidden_sizes: tuple[int, int]) -> nn.Sequential:
    hidden_1, hidden_2 = hidden_sizes
    return nn.Sequential(
        nn.Linear(input_dim, hidden_1),
        nn.ReLU(),
        nn.Linear(hidden_1, hidden_2),
        nn.ReLU(),
    )


class PPOPolicy(nn.Module):
    def __init__(
        self, input_dim: int, action_space: gym.Space, hidden_sizes: tuple[int, int]
    ) -> None:
        super().__init__()
        self.action_space = action_space
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)
        self.base = _build_mlp(input_dim, hidden_sizes)

        if self.is_discrete:
            action_dim = int(action_space.n)
            self.actor = nn.Linear(hidden_sizes[-1], action_dim)
            self.log_std = None
        elif isinstance(action_space, gym.spaces.Box):
            action_dim = int(action_space.shape[0])
            self.actor = nn.Linear(hidden_sizes[-1], action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        else:
            raise ValueError("PPO soporta acciones Discrete o Box.")

        self.critic = nn.Linear(hidden_sizes[-1], 1)

    def _distribution(self, features: torch.Tensor) -> Tuple[torch.distributions.Distribution, torch.Tensor]:
        logits_or_mean = self.actor(features)
        if self.is_discrete:
            dist = Categorical(logits=logits_or_mean)
            return dist, logits_or_mean
        if self.log_std is None:
            raise RuntimeError("log_std no inicializado para espacio continuo.")
        std = torch.exp(self.log_std)
        dist = Normal(logits_or_mean, std)
        return dist, logits_or_mean

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.base(obs)
        return self.critic(features).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.base(obs)
        dist, _ = self._distribution(features)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        if not self.is_discrete:
            log_prob = log_prob.sum(-1)
        entropy = dist.entropy()
        if not self.is_discrete:
            entropy = entropy.sum(-1)
        value = self.critic(features).squeeze(-1)
        return action, log_prob, entropy, value

    def get_deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.base(obs)
        dist, logits_or_mean = self._distribution(features)
        if self.is_discrete:
            return torch.argmax(logits_or_mean, dim=-1)
        return logits_or_mean
