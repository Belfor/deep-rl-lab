from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable

import gymnasium as gym

from dqn.config import DQNConfig, load_config, merge_config
from dqn.training import evaluate_dqn, train_dqn
from ppo.training import evaluate_ppo, train_ppo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena un agente DQN con Gymnasium.")
    parser.add_argument("--config", type=str, default=None, help="Ruta a JSON/YAML.")
    parser.add_argument("--list-envs", action="store_true", help="Lista entornos disponibles.")
    parser.add_argument("--env-id", type=str, default=None, help="ID del entorno Gymnasium.")
    parser.add_argument("--algo", type=str, default=None, choices=["dqn", "ppo"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--min-buffer-size", type=int, default=None)
    parser.add_argument("--target-update-steps", type=int, default=None)
    parser.add_argument("--train-every-steps", type=int, default=None)
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-end", type=float, default=None)
    parser.add_argument("--epsilon-decay", type=float, default=None)
    parser.add_argument("--hidden-sizes", type=int, nargs=2, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--render-mode", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--clip-eps", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--value-coef", type=float, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--normalize-advantages", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--plot-metrics", action="store_true")
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--video-episodes", type=int, default=None)
    return parser.parse_args()


def _cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for key, value in vars(args).items():
        if key in {"config", "list_envs"}:
            continue
        if isinstance(value, bool):
            if value:
                overrides[key.replace("-", "_")] = value
            continue
        if value is not None:
            overrides[key.replace("-", "_")] = value
    return overrides


def _group_envs(env_ids: Iterable[str]) -> Dict[str, list[str]]:
    grouped: Dict[str, list[str]] = {}
    for env_id in sorted(env_ids):
        if "/" in env_id:
            prefix, name = env_id.split("/", 1)
        else:
            prefix, name = "misc", env_id
        grouped.setdefault(prefix, []).append(name)
    return grouped


def list_envs() -> None:
    registry = gym.envs.registry
    env_ids = list(registry.keys())
    grouped = _group_envs(env_ids)
    for prefix in sorted(grouped):
        print(f"[{prefix}]")
        for name in grouped[prefix]:
            full_id = f"{prefix}/{name}" if prefix != "misc" else name
            spec = registry.get(full_id)
            entry_point = getattr(spec, "entry_point", None)
            entry_display = entry_point if entry_point is not None else "<built-in>"
            print(f"  {name} -> {entry_display}")
        print("")
    print(f"Total entornos: {len(env_ids)}")


def main() -> None:
    args = parse_args()
    if args.list_envs:
        list_envs()
        return

    base_config = DQNConfig()
    file_config = load_config(args.config)
    merged = merge_config(base_config, file_config)
    merged = merge_config(merged, _cli_overrides(args))

    if merged.eval_only:
        if merged.algo == "ppo":
            evaluate_ppo(
                env_id=merged.env_id,
                seed=merged.seed,
                episodes=merged.eval_episodes,
                max_steps=merged.max_steps,
                hidden_sizes=merged.hidden_sizes,
                render_mode=merged.render_mode,
                device=merged.device,
                save_dir=merged.save_dir,
                record_video=merged.record_video,
                load_model=merged.load_model,
                video_episodes=merged.video_episodes,
                plot_metrics=merged.plot_metrics,
            )
        else:
            evaluate_dqn(
                env_id=merged.env_id,
                seed=merged.seed,
                episodes=merged.eval_episodes,
                max_steps=merged.max_steps,
                hidden_sizes=merged.hidden_sizes,
                render_mode=merged.render_mode,
                device=merged.device,
                save_dir=merged.save_dir,
                record_video=merged.record_video,
                load_model=merged.load_model,
                video_episodes=merged.video_episodes,
                plot_metrics=merged.plot_metrics,
            )
        return

    if merged.algo == "ppo":
        train_ppo(
            env_id=merged.env_id,
            seed=merged.seed,
            episodes=merged.episodes,
            max_steps=merged.max_steps,
            gamma=merged.gamma,
            learning_rate=merged.learning_rate,
            hidden_sizes=merged.hidden_sizes,
            eval_episodes=merged.eval_episodes,
            eval_every=merged.eval_every,
            render_mode=merged.render_mode,
            device=merged.device,
            save_dir=merged.save_dir,
            record_video=merged.record_video,
            plot_metrics=merged.plot_metrics,
            load_model=merged.load_model,
            video_episodes=merged.video_episodes,
            gae_lambda=merged.gae_lambda,
            clip_eps=merged.clip_eps,
            entropy_coef=merged.entropy_coef,
            value_coef=merged.value_coef,
            rollout_steps=merged.rollout_steps,
            ppo_epochs=merged.ppo_epochs,
            minibatch_size=merged.minibatch_size,
            max_grad_norm=merged.max_grad_norm,
            normalize_advantages=merged.normalize_advantages,
        )
        return

    train_dqn(
        env_id=merged.env_id,
        seed=merged.seed,
        episodes=merged.episodes,
        max_steps=merged.max_steps,
        gamma=merged.gamma,
        learning_rate=merged.learning_rate,
        batch_size=merged.batch_size,
        buffer_size=merged.buffer_size,
        min_buffer_size=merged.min_buffer_size,
        target_update_steps=merged.target_update_steps,
        train_every_steps=merged.train_every_steps,
        epsilon_start=merged.epsilon_start,
        epsilon_end=merged.epsilon_end,
        epsilon_decay=merged.epsilon_decay,
        hidden_sizes=merged.hidden_sizes,
        eval_episodes=merged.eval_episodes,
        eval_every=merged.eval_every,
        render_mode=merged.render_mode,
        device=merged.device,
        save_dir=merged.save_dir,
        record_video=merged.record_video,
        plot_metrics=merged.plot_metrics,
        load_model=merged.load_model,
        video_episodes=merged.video_episodes,
    )


if __name__ == "__main__":
    main()
