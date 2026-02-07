from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import gymnasium as gym
import numpy as np
import torch

from dqn.envs import flatten_observation, make_env
from dqn.io_utils import plot_metrics as plot_metrics_chart, prepare_run_dirs, write_metrics_csv
from ppo.policy import PPOPolicy
from ppo.rollout import RolloutBuffer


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


def _get_obs_dim(observation_space: gym.Space) -> int:
    if not isinstance(observation_space, gym.spaces.Box):
        raise ValueError("PPO básico soporta observaciones tipo Box.")
    obs_shape = observation_space.shape
    if obs_shape is None:
        raise ValueError("La observación no tiene shape definido.")
    return int(np.prod(obs_shape))


def _select_action(policy: PPOPolicy, obs: np.ndarray, device: torch.device) -> tuple:
    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        action, log_prob, _, value = policy.get_action_and_value(obs_tensor)
    return action.squeeze(0), float(log_prob.item()), float(value.item())


def _clip_action(action: np.ndarray, action_space: gym.Space) -> np.ndarray | int:
    if isinstance(action_space, gym.spaces.Box):
        return np.clip(action, action_space.low, action_space.high)
    return int(action)


def _evaluate(
    policy: PPOPolicy,
    env_id: str,
    episodes: int,
    seed: int,
    max_steps: int,
    render_mode: Optional[str],
    video_dir: Optional[Path],
    video_episodes: int,
    device: torch.device,
) -> float:
    env = _make_eval_env(env_id, seed, render_mode, video_dir, video_episodes)
    rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        state = flatten_observation(state)
        total_reward = 0.0
        done = False
        step_count = 0
        while not done:
            obs_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = policy.get_deterministic_action(obs_tensor)
            action_np = action.squeeze(0).cpu().numpy()
            env_action = _clip_action(action_np, env.action_space)
            next_state, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            state = flatten_observation(next_state)
            total_reward += reward
            step_count += 1
            if max_steps > 0 and step_count >= max_steps:
                break
        rewards.append(total_reward)
    env.close()
    return float(np.mean(rewards)) if rewards else 0.0


def _update_policy(
    policy: PPOPolicy,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    clip_eps: float,
    value_coef: float,
    entropy_coef: float,
    ppo_epochs: int,
    minibatch_size: int,
    max_grad_norm: float,
    normalize_advantages: bool,
    device: torch.device,
) -> float:
    total_loss = 0.0
    update_steps = 0

    if buffer.advantages is None or buffer.returns is None:
        raise RuntimeError("Buffer sin ventajas calculadas.")

    if normalize_advantages:
        adv = buffer.advantages
        buffer.advantages = (adv - adv.mean()) / (adv.std() + 1e-8)

    for _ in range(ppo_epochs):
        for batch in buffer.get_batches(minibatch_size, device):
            _, new_log_prob, entropy, values = policy.get_action_and_value(
                batch.observations, batch.actions
            )
            ratio = torch.exp(new_log_prob - batch.log_probs)
            unclipped = ratio * batch.advantages
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * batch.advantages
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = ((batch.returns - values) ** 2).mean()
            entropy_loss = -entropy.mean()

            loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            total_loss += float(loss.item())
            update_steps += 1

    return total_loss / max(update_steps, 1)


def train_ppo(
    env_id: str,
    seed: int,
    episodes: int,
    max_steps: int,
    gamma: float,
    learning_rate: float,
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
    gae_lambda: float,
    clip_eps: float,
    entropy_coef: float,
    value_coef: float,
    rollout_steps: int,
    ppo_epochs: int,
    minibatch_size: int,
    max_grad_norm: float,
    normalize_advantages: bool,
) -> TrainingResult:
    run_paths = prepare_run_dirs(save_dir)
    env = make_env(env_id, seed=seed, render_mode=render_mode)
    input_dim = _get_obs_dim(env.observation_space)
    eval_render_mode = "rgb_array" if record_video else render_mode

    policy = PPOPolicy(input_dim, env.action_space, hidden_sizes).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    if load_model:
        state = torch.load(load_model, map_location=device)
        policy.load_state_dict(state)

    buffer = RolloutBuffer(rollout_steps, input_dim, env.action_space)

    best_score = float("-inf")
    best_path = run_paths.model_dir / "best_model.pt"
    eval_enabled = eval_episodes > 0 and eval_every > 0

    episode_rewards: List[float] = []
    episode_losses: List[Optional[float]] = []
    last_update_loss: Optional[float] = None

    state, _ = env.reset()
    state = flatten_observation(state)

    for episode in range(1, episodes + 1):
        total_reward = 0.0
        done = False

        for _ in range(max_steps):
            action_tensor, log_prob, value = _select_action(policy, state, torch.device(device))
            action_np = action_tensor.cpu().numpy()
            env_action = _clip_action(action_np, env.action_space)

            next_state, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            next_state = flatten_observation(next_state)

            buffer.add(state, action_np, log_prob, float(reward), done, value)
            state = next_state
            total_reward += reward

            if len(buffer) >= rollout_steps:
                last_value = 0.0
                if not done:
                    obs_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    with torch.no_grad():
                        last_value = float(policy.get_value(obs_tensor).item())
                buffer.compute_returns_advantages(last_value, gamma, gae_lambda)
                last_update_loss = _update_policy(
                    policy,
                    optimizer,
                    buffer,
                    clip_eps,
                    value_coef,
                    entropy_coef,
                    ppo_epochs,
                    minibatch_size,
                    max_grad_norm,
                    normalize_advantages,
                    torch.device(device),
                )
                buffer.clear()

            if done:
                break

        episode_rewards.append(float(total_reward))
        episode_losses.append(last_update_loss)

        state, _ = env.reset()
        state = flatten_observation(state)

        eval_score: Optional[float] = None
        if eval_enabled and episode % eval_every == 0:
            eval_score = _evaluate(
                policy,
                env_id,
                eval_episodes,
                seed,
                max_steps,
                eval_render_mode,
                run_paths.video_dir if record_video else None,
                video_episodes,
                torch.device(device),
            )
            print(
                f"Episodio {episode}: recompensa {total_reward:.1f}, eval {eval_score:.1f}"
            )
        else:
            print(f"Episodio {episode}: recompensa {total_reward:.1f}")

        if eval_enabled:
            if eval_score is not None and eval_score > best_score:
                best_score = eval_score
                torch.save(policy.state_dict(), best_path)
        else:
            if total_reward > best_score:
                best_score = total_reward
                torch.save(policy.state_dict(), best_path)

    if len(buffer) > 0:
        buffer.compute_returns_advantages(0.0, gamma, gae_lambda)
        last_update_loss = _update_policy(
            policy,
            optimizer,
            buffer,
            clip_eps,
            value_coef,
            entropy_coef,
            ppo_epochs,
            minibatch_size,
            max_grad_norm,
            normalize_advantages,
            torch.device(device),
        )
        buffer.clear()
        if episode_losses:
            episode_losses[-1] = last_update_loss

    final_model_path = run_paths.model_dir / "final_model.pt"
    torch.save(policy.state_dict(), final_model_path)

    metrics_path = run_paths.metrics_dir / "metrics.csv"
    write_metrics_csv(metrics_path, episode_rewards, episode_losses)
    if plot_metrics:
        plot_metrics_chart(run_paths.metrics_dir / "metrics.png", episode_rewards, episode_losses)

    env.close()
    return TrainingResult(episode_rewards=episode_rewards, episode_losses=episode_losses)


def evaluate_ppo(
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
    input_dim = _get_obs_dim(env.observation_space)

    policy = PPOPolicy(input_dim, env.action_space, hidden_sizes).to(device)
    state = torch.load(load_model, map_location=device)
    policy.load_state_dict(state)

    episode_rewards: List[float] = []
    episode_losses: List[Optional[float]] = []

    for _ in range(episodes):
        state, _ = env.reset()
        state = flatten_observation(state)
        total_reward = 0.0
        done = False
        step_count = 0
        while not done:
            obs_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = policy.get_deterministic_action(obs_tensor)
            action_np = action.squeeze(0).cpu().numpy()
            env_action = _clip_action(action_np, env.action_space)
            next_state, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            state = flatten_observation(next_state)
            total_reward += reward
            step_count += 1
            if max_steps > 0 and step_count >= max_steps:
                break

        episode_rewards.append(float(total_reward))
        episode_losses.append(None)

    metrics_path = run_paths.metrics_dir / "metrics.csv"
    write_metrics_csv(metrics_path, episode_rewards, episode_losses)
    if plot_metrics:
        plot_metrics_chart(run_paths.metrics_dir / "metrics.png", episode_rewards, episode_losses)

    env.close()
    average_reward = float(np.mean(episode_rewards)) if episode_rewards else 0.0
    print(f"Eval promedio: {average_reward:.1f}")
    return average_reward
