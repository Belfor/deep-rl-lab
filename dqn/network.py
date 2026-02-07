from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden_sizes: tuple[int, int]) -> None:
        super().__init__()
        hidden_1, hidden_2 = hidden_sizes
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, action_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)
