from __future__ import annotations

from typing import Tuple, Optional

import gymnasium as gym
import numpy as np


def make_env(env_id: str, seed: int, render_mode: Optional[str] = None) -> gym.Env:
    env = gym.make(env_id, render_mode=render_mode)
    env.reset(seed=seed)
    return env


def get_env_dims(env: gym.Env) -> Tuple[int, int]:
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError("DQN básico soporta solo acciones discretas.")
    action_dim = env.action_space.n
    if not isinstance(env.observation_space, gym.spaces.Box):
        raise ValueError("DQN básico soporta solo observaciones tipo Box.")
    obs_shape = env.observation_space.shape
    if obs_shape is None:
        raise ValueError("La observación no tiene shape definido.")
    input_dim = int(np.prod(obs_shape))
    return input_dim, action_dim


def flatten_observation(observation: np.ndarray) -> np.ndarray:
    return np.asarray(observation, dtype=np.float32).reshape(-1)
