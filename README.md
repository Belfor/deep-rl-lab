# Proyecto DQN con Gymnasium

Este proyecto permite entrenar un agente DQN en diferentes entornos de Gymnasium usando parámetros por línea de comandos y archivos de configuración.

## Requisitos

- Python 3.10+
- Dependencias: `gymnasium`, `torch`, `numpy`, `pyyaml`, `moviepy`, `imageio-ffmpeg`, `pygame`, `matplotlib`

Instalación:

```bash
pip install -r requirements.txt
```

## Uso rápido

Entrenamiento básico con CartPole:

```bash
python train.py --env-id CartPole-v1 --episodes 300
```

Entrenamiento con archivo JSON/YAML:

```bash
python train.py --config config.json --env-id CartPole-v1 --record-video --plot-metrics
```

Evaluación con modelo guardado:

```bash
python train.py --eval-only --load-model runs/20240206-120000/models/best_model.pt --record-video
```

Entrenamiento con PPO (discreto o continuo):

```bash
python train.py --algo ppo --env-id CartPole-v1 --episodes 300
python train.py --algo ppo --env-id BipedalWalker-v3 --episodes 500
```

Listado de entornos disponibles:

```bash
python train.py --list-envs
```

Ejemplo de `config.json`:

```json
{
  "env_id": "CartPole-v1",
  "episodes": 300,
  "hidden_sizes": [128, 128],
  "eval_every": 50
}
```

## Resultados

Cada ejecución crea `runs/<timestamp>/` con:

- `models/`: `final_model.pt` y `best_model.pt`.
- `metrics/metrics.csv` y opcional `metrics/metrics.png`.
- `videos/` con MP4 cuando `--record-video` está activo.

## Parámetros principales

- `--env-id`: ID del entorno Gymnasium.
- `--algo`: `dqn` (default) o `ppo`.
- `--episodes`: número de episodios.
- `--max-steps`: pasos máximos por episodio.
- `--learning-rate`: tasa de aprendizaje.
- `--buffer-size`: tamaño del replay buffer (DQN).
- `--hidden-sizes`: tamaño de las capas ocultas.
- `--device`: `cpu` o `cuda`.
- `--save-dir`: carpeta base para los runs (por defecto `runs/`).
- `--record-video`: guarda videos MP4 en `runs/<timestamp>/videos/`.
- `--plot-metrics`: genera un PNG con recompensas/losses (requiere `matplotlib`).
- `--load-model`: ruta a un `state_dict` para reanudar o evaluar.
- `--eval-only`: evalúa sin entrenar.
- `--video-episodes`: cantidad de episodios grabados en video.
- `--list-envs`: lista entornos registrados en Gymnasium.
- `--gae-lambda`: factor GAE (PPO).
- `--clip-eps`: parámetro de clipping (PPO).
- `--entropy-coef`: coeficiente de entropía (PPO).
- `--value-coef`: coeficiente del value loss (PPO).
- `--rollout-steps`: pasos por rollout (PPO).
- `--ppo-epochs`: épocas por actualización (PPO).
- `--minibatch-size`: tamaño de minibatch (PPO).
- `--max-grad-norm`: clipping de gradiente (PPO).
- `--normalize-advantages`: normaliza ventajas (PPO).

## Extensión a nuevos entornos

El script acepta cualquier entorno compatible con Gymnasium. Para entornos propios, regístralos en Gymnasium y pásalos con `--env-id`.
