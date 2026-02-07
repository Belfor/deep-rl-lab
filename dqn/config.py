from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    seed: int = 42
    episodes: int = 500
    algo: str = "dqn"
    max_steps: int = 500
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    min_buffer_size: int = 1_000
    target_update_steps: int = 1_000
    train_every_steps: int = 4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    hidden_sizes: tuple[int, int] = (128, 128)
    eval_episodes: int = 5
    eval_every: int = 50
    render_mode: Optional[str] = None
    device: str = "cpu"
    save_dir: str = "runs"
    record_video: bool = False
    plot_metrics: bool = False
    load_model: Optional[str] = None
    eval_only: bool = False
    video_episodes: int = 1
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    rollout_steps: int = 2048
    ppo_epochs: int = 10
    minibatch_size: int = 64
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyYAML no está instalado. Instálalo o usa JSON."
        ) from exc
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("El YAML debe contener un objeto en la raíz.")
    return data


def load_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"No existe el archivo de config: {file_path}")
    if file_path.suffix.lower() == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    elif file_path.suffix.lower() in {".yaml", ".yml"}:
        data = _load_yaml(file_path)
    else:
        raise ValueError("Extensión no soportada, usa JSON o YAML.")
    if not isinstance(data, dict):
        raise ValueError("El config debe ser un objeto JSON/YAML.")
    return data


def merge_config(base: DQNConfig, overrides: Dict[str, Any]) -> DQNConfig:
    allowed_fields = {field.name for field in fields(DQNConfig)}
    filtered = {key: value for key, value in overrides.items() if key in allowed_fields}
    if "hidden_sizes" in filtered and isinstance(filtered["hidden_sizes"], list):
        filtered["hidden_sizes"] = tuple(filtered["hidden_sizes"])
    return DQNConfig(**{**base.__dict__, **filtered})
