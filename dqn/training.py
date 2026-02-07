from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import gymnasium as gym
import numpy as np
import torch

from dqn.agent import DQNAgent, DQNAgentConfig
from dqn.envs import flatten_observation, get_env_dims, make_env
from dqn.io_utils import plot_metrics as plot_metrics_chart, prepare_run_dirs, write_metrics_csv
from dqn.replay_buffer import ReplayBuffer


@dataclass
class TrainingResult:
    episode_rewards: List[float]
    episode_losses: List[Optional[float]]


def _make_eval_env(
    env_id: str,
    seed: int,
    render_mode: Optional[str],
    video_dir: Optional[Path],
    video_episodes: int,
) -> gym.Env:
    env = make_env(env_id, seed=seed, render_mode=render_mode)
    if video_dir is not None and video_episodes > 0:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_dir),
            episode_trigger=lambda episode_id: episode_id < video_episodes,
            name_prefix="eval",
        )
    return env


def _evaluate(
    agent: DQNAgent,
    env_id: str,
    episodes: int,
    seed: int,
    render_mode: Optional[str],
    video_dir: Optional[Path],
    video_episodes: int,
) -> float:
    env = _make_eval_env(env_id, seed, render_mode, video_dir, video_episodes)
    rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        state = flatten_observation(state)
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = flatten_observation(next_state)
            total_reward += reward
        rewards.append(total_reward)
    env.close()
    return float(np.mean(rewards)) if rewards else 0.0


def train_dqn(
    env_id: str,
    seed: int,
    episodes: int,
    max_steps: int,
    gamma: float,
    learning_rate: float,
    batch_size: int,
    buffer_size: int,
    min_buffer_size: int,
    target_update_steps: int,
    train_every_steps: int,
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay: float,
    hidden_sizes: tuple[int, int],
    eval_episodes: int,
    eval_every: int,
    render_mode: str | None,
    device: str,
    save_dir: str,
    record_video: bool,
    plot_metrics: bool,
    load_model: Optional[str],
    video_episodes: int,
) -> TrainingResult:
    run_paths = prepare_run_dirs(save_dir)
    env = make_env(env_id, seed=seed, render_mode=render_mode)
    input_dim, action_dim = get_env_dims(env)
    eval_render_mode = "rgb_array" if record_video else render_mode

    buffer = ReplayBuffer(buffer_size)
    agent_config = DQNAgentConfig(
        gamma=gamma,
        learning_rate=learning_rate,
        batch_size=batch_size,
        target_update_steps=target_update_steps,
        train_every_steps=train_every_steps,
        device=torch.device(device),
    )
    agent = DQNAgent(input_dim, action_dim, hidden_sizes, agent_config)
    agent.set_buffer(buffer)
    if load_model:
        agent.load(load_model)

    best_score = float("-inf")
    best_path = run_paths.model_dir / "best_model.pt"

    epsilon = epsilon_start
    episode_rewards: List[float] = []
    episode_losses: List[Optional[float]] = []
    eval_enabled = eval_episodes > 0 and eval_every > 0

    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        state = flatten_observation(state)
        total_reward = 0.0
        episode_step_losses: List[float] = []

        for _ in range(max_steps):
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = flatten_observation(next_state)

            agent.store_transition(state, action, reward, next_state, done)
            agent.step()

            if buffer.ready(min_buffer_size) and agent.should_train():
                loss = agent.train_step()
                episode_step_losses.append(loss)

            agent.maybe_update_target()

            state = next_state
            total_reward += reward
            if done:
                break

        avg_loss = float(np.mean(episode_step_losses)) if episode_step_losses else None
        episode_rewards.append(total_reward)
        episode_losses.append(avg_loss)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        eval_score: Optional[float] = None
        if eval_enabled and episode % eval_every == 0:
            eval_score = _evaluate(
                agent,
                env_id,
                eval_episodes,
                seed,
                eval_render_mode,
                run_paths.video_dir if record_video else None,
                video_episodes,
            )
            print(
                f"Episodio {episode}: recompensa {total_reward:.1f}, "
                f"epsilon {epsilon:.3f}, eval {eval_score:.1f}"
            )
        else:
            print(
                f"Episodio {episode}: recompensa {total_reward:.1f}, "
                f"epsilon {epsilon:.3f}"
            )

        if eval_enabled:
            if eval_score is not None and eval_score > best_score:
                best_score = eval_score
                agent.save(str(best_path))
        else:
            if total_reward > best_score:
                best_score = total_reward
                agent.save(str(best_path))

    final_model_path = run_paths.model_dir / "final_model.pt"
    agent.save(str(final_model_path))

    metrics_path = run_paths.metrics_dir / "metrics.csv"
    write_metrics_csv(metrics_path, episode_rewards, episode_losses)
    if plot_metrics:
        plot_metrics_chart(run_paths.metrics_dir / "metrics.png", episode_rewards, episode_losses)

    env.close()
    return TrainingResult(episode_rewards=episode_rewards, episode_losses=episode_losses)


def evaluate_dqn(
    env_id: str,
    seed: int,
    episodes: int,
    max_steps: int,
    hidden_sizes: tuple[int, int],
    render_mode: str | None,
    device: str,
    save_dir: str,
    record_video: bool,
    load_model: Optional[str],
    video_episodes: int,
    plot_metrics: bool = False,
) -> float:
    if not load_model:
        raise ValueError("Debes indicar --load-model para evaluar.")

    run_paths = prepare_run_dirs(save_dir)
    eval_render_mode = "rgb_array" if record_video else render_mode
    env = _make_eval_env(
        env_id,
        seed,
        eval_render_mode,
        run_paths.video_dir if record_video else None,
        video_episodes,
    )
    input_dim, action_dim = get_env_dims(env)

    agent_config = DQNAgentConfig(
        gamma=0.99,
        learning_rate=1e-3,
        batch_size=1,
        target_update_steps=1,
        train_every_steps=1,
        device=torch.device(device),
    )
    agent = DQNAgent(input_dim, action_dim, hidden_sizes, agent_config)
    agent.load(load_model)

    episode_rewards: List[float] = []
    episode_losses: List[Optional[float]] = []

    for _ in range(episodes):
        state, _ = env.reset()
        state = flatten_observation(state)
        total_reward = 0.0

        for _ in range(max_steps):
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = flatten_observation(next_state)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_losses.append(None)

    metrics_path = run_paths.metrics_dir / "metrics.csv"
    write_metrics_csv(metrics_path, episode_rewards, episode_losses)
    if plot_metrics:
        plot_metrics_chart(run_paths.metrics_dir / "metrics.png", episode_rewards, episode_losses)

    env.close()
    average_reward = float(np.mean(episode_rewards)) if episode_rewards else 0.0
    print(f"Eval promedio: {average_reward:.1f}")
    return average_reward
