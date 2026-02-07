from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import csv
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class RunPaths:
    run_dir: Path
    model_dir: Path
    video_dir: Path
    metrics_dir: Path


def prepare_run_dirs(base_dir: str) -> RunPaths:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(base_dir) / timestamp
    model_dir = run_dir / "models"
    video_dir = run_dir / "videos"
    metrics_dir = run_dir / "metrics"
    model_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(run_dir=run_dir, model_dir=model_dir, video_dir=video_dir, metrics_dir=metrics_dir)


def write_metrics_csv(
    path: Path, episode_rewards: Iterable[float], episode_losses: Iterable[Optional[float]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "reward", "avg_loss"])
        for idx, (reward, loss) in enumerate(zip(episode_rewards, episode_losses), start=1):
            writer.writerow([idx, f"{reward:.6f}", "" if loss is None else f"{loss:.6f}"])


def plot_metrics(
    path: Path, episode_rewards: Iterable[float], episode_losses: Iterable[Optional[float]]
) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError:
        print("matplotlib no está instalado; se omite el gráfico.")
        return

    rewards = list(episode_rewards)
    losses = [loss for loss in episode_losses if loss is not None]

    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    axes[0].plot(rewards)
    axes[0].set_title("Recompensa por episodio")
    axes[0].set_xlabel("Episodio")
    axes[0].set_ylabel("Recompensa")

    if losses:
        axes[1].plot(losses)
        axes[1].set_title("Loss promedio por episodio")
        axes[1].set_xlabel("Episodio")
        axes[1].set_ylabel("Loss")
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "No hay losses registrados", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
