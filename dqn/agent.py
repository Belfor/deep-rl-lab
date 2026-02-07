from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import nn

from dqn.network import QNetwork
from dqn.replay_buffer import ReplayBuffer, Transition


def _to_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.float32, device=device)


@dataclass
class DQNAgentConfig:
    gamma: float
    learning_rate: float
    batch_size: int
    target_update_steps: int
    train_every_steps: int
    device: torch.device


class DQNAgent:
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int],
        config: DQNAgentConfig,
    ) -> None:
        self.action_dim = action_dim
        self.config = config
        self.device = config.device
        self.policy_net = QNetwork(input_dim, action_dim, hidden_sizes).to(self.device)
        self.target_net = QNetwork(input_dim, action_dim, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(capacity=1)
        self._steps = 0

    def set_buffer(self, buffer: ReplayBuffer) -> None:
        self.buffer = buffer

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if np.random.rand() < epsilon:
            return np.random.randint(self.action_dim)
        state_tensor = _to_tensor(state, self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool
    ) -> None:
        self.buffer.add(Transition(state, action, reward, next_state, done))

    def train_step(self) -> float:
        states, actions, rewards, next_states, dones = self.buffer.sample(self.config.batch_size)
        states_tensor = _to_tensor(states, self.device)
        next_states_tensor = _to_tensor(next_states, self.device)
        actions_tensor = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_tensor = _to_tensor(rewards, self.device).unsqueeze(1)
        dones_tensor = _to_tensor(dones, self.device).unsqueeze(1)

        current_q = self.policy_net(states_tensor).gather(1, actions_tensor)
        with torch.no_grad():
            next_q = self.target_net(next_states_tensor).max(1, keepdim=True)[0]
            target_q = rewards_tensor + (1 - dones_tensor) * self.config.gamma * next_q

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def maybe_update_target(self) -> None:
        if self._steps % self.config.target_update_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def step(self) -> None:
        self._steps += 1

    def should_train(self) -> bool:
        return self._steps % self.config.train_every_steps == 0

    def get_steps(self) -> int:
        return self._steps

    def save(self, path: str) -> None:
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state)
        self.target_net.load_state_dict(self.policy_net.state_dict())
