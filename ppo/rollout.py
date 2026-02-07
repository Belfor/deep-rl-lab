from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import gymnasium as gym
import numpy as np
import torch


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class RolloutBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_space: gym.Space) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_space = action_space
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)
        self._reset_storage()

    def _reset_storage(self) -> None:
        self.observations: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[float] = []
        self.rewards: list[float] = []
        self.dones: list[float] = []
        self.values: list[float] = []
        self.returns: np.ndarray | None = None
        self.advantages: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.observations.append(observation)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(float(done))
        self.values.append(value)

    def compute_returns_advantages(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        advantages = np.zeros(len(self.rewards), dtype=np.float32)
        returns = np.zeros(len(self.rewards), dtype=np.float32)
        last_advantage = 0.0
        for step in reversed(range(len(self.rewards))):
            mask = 1.0 - self.dones[step]
            delta = self.rewards[step] + gamma * last_value * mask - self.values[step]
            last_advantage = delta + gamma * gae_lambda * mask * last_advantage
            advantages[step] = last_advantage
            returns[step] = advantages[step] + self.values[step]
            last_value = self.values[step]
        self.advantages = advantages
        self.returns = returns

    def get_batches(self, minibatch_size: int, device: torch.device) -> Iterator[RolloutBatch]:
        if self.returns is None or self.advantages is None:
            raise RuntimeError("Debes calcular returns y advantages antes de iterar.")

        observations = torch.tensor(np.array(self.observations), dtype=torch.float32, device=device)
        if self.is_discrete:
            actions = torch.tensor(np.array(self.actions), dtype=torch.int64, device=device)
        else:
            actions = torch.tensor(np.array(self.actions), dtype=torch.float32, device=device)
        log_probs = torch.tensor(np.array(self.log_probs), dtype=torch.float32, device=device)
        returns = torch.tensor(self.returns, dtype=torch.float32, device=device)
        advantages = torch.tensor(self.advantages, dtype=torch.float32, device=device)

        indices = np.arange(len(self.rewards))
        np.random.shuffle(indices)
        for start in range(0, len(indices), minibatch_size):
            batch_idx = indices[start : start + minibatch_size]
            yield RolloutBatch(
                observations=observations[batch_idx],
                actions=actions[batch_idx],
                log_probs=log_probs[batch_idx],
                returns=returns[batch_idx],
                advantages=advantages[batch_idx],
            )

    def clear(self) -> None:
        self._reset_storage()
