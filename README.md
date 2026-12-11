# Glider Soaring RL

Reinforcement learning for autonomous cross-country soaring. A simulated ASK-21 glider
learns to fly a triangle task by finding and climbing in thermals. Policies can be
warm-started by imitation learning on real Florida flights downloaded from WeGlide, then
trained with recurrent PPO in a Numba-accelerated Gymnasium simulator.

```mermaid
flowchart LR
    WG["WeGlide flights"] --> DB[("fl_weglide.sqlite")]
    DB --> BC["Behavioral cloning<br/>(LSTM policy)"]
    BC -->|"weights + normalizer"| PPO["Recurrent PPO"]
    ENV["SoaringEnv<br/>glider, thermals, wind, task"] --> PPO
    PPO --> EVAL["Evaluation, plots, videos"]
    DB --> TP["Thermal prediction<br/>(ERA5 + U-Net, optional)"]
```

## Results

Baseline (original recurrent PPO setup) against the current best agent, on the same task,
thermals and start. The best agent is an MLP PPO with egocentric observations, the energy
reward, and a warm start from a scripted thermalling pilot.

![Baseline vs best agent, seed 10012: the best agent climbs in thermals and finishes](docs/media/baseline_vs_champion_seed10012.gif)

![Baseline vs best agent, seed 10013: the best agent recovers from about 170 m in a thermal and finishes](docs/media/baseline_vs_champion_seed10013.gif)

On 30 fixed easy test tasks:

| Agent | Finished | Crashed | Climbed per flight | Circling in lift per flight |
|-------|----------|---------|--------------------|-----------------------------|
| Baseline | 0 / 30 | 30 / 30 | 132 m | 0 s |
| Scripted thermalling pilot | 23 / 30 | 7 / 30 | 641 m | 637 s |
| Best agent | 27 / 30 | 3 / 30 | 701 m | 565 s |

### How the final policy is built

Only the first step is imitation learning. Everything after it is PPO, each stage starting from the
checkpoint before it. Real WeGlide flights set the simulator's thermal sizes and strengths; the
behavioural cloning on real flights (the original baseline) is not part of the final policy.

```mermaid
flowchart TD
    WG["WeGlide flights"] -->|"thermal sizes and strengths"| SIM["SoaringEnv simulator"]
    SIM --> PILOT["Scripted thermalling pilot<br/>200 demo flights, 140 finish"]
    PILOT --> IL["Supervised warm start<br/>actor: MSE on pilot actions<br/>critic: discounted returns"]
    IL --> C5["PPO on the 3 x 15 km triangle<br/>checkpoint picked on 50 validation tasks<br/>small-triangle agent: 27/30"]
    C5 --> X1["PPO fine-tune on the 3 x 50 km triangle<br/>large-triangle agent: 14/30"]
    X1 --> G4["PPO on random tasks (1 to 3 turnpoints, 30 to 200 km)<br/>height valued at L/D 34, wind added to observations<br/>checkpoint picked on 50 validation tasks"]
    G4 --> TEST["General agent<br/>29/30 large triangles, 47/180 unseen tasks"]

    classDef data fill:#eef2f7,stroke:#7a8ca3,color:#1f2d3d
    classDef il fill:#fff2d6,stroke:#c9962b,color:#3d2c00
    classDef rl fill:#dff3e4,stroke:#3c8d57,color:#0f3a1e
    classDef result fill:#e3ecfb,stroke:#3b6fc4,color:#0d2a5c
    class WG,SIM,PILOT data
    class IL il
    class C5,X1,G4 rl
    class TEST result
```

Yellow: imitation learning. Green: reinforcement learning (PPO). The scores are finished flights on held-out test tasks.

### General agent: larger and random tasks

A second agent is trained on random tasks: 1 to 3 turnpoints, 30 to 200 km, varying thermal
density and wind. It is tested on 180 tasks it never saw, including longer, weaker, windier and
5-turnpoint tasks outside its training range.

![Large triangle, 3 x 50 km, seed 10003: the small-triangle agent glides down, the general agent uses 18 thermals and finishes](docs/media/phase2/xl_seed10003.gif)

![197 km task with 5 turnpoints, seed 38000: the scripted pilot crashes, the general agent finishes](docs/media/phase2/five_turnpoints_seed38000.gif)

| Agent | Large triangle (30 tasks) | Unseen random tasks (180) |
|-------|---------------------------|---------------------------|
| Small-triangle best agent | 0 / 30 | 13 / 180 |
| Scripted thermalling pilot | 2 / 30 | 24 / 180 |
| General agent | 29 / 30 | 47 / 180 |

On the large triangle the general agent uses about 15 thermals per finished flight.

Method, every challenger and the open problems are in the
[experiment log](experiments/EXPERIMENTS.md).

## Components

| Part | Where | What it does |
|------|-------|--------------|
| Data pipeline | `data.py` | Downloads WeGlide flights, detects thermals, stores them in SQLite |
| Simulator | `soaring_rl/envs/` | Gymnasium env: ASK-21 dynamics, thermal field, wind, triangle task |
| Imitation learning | `soaring_rl/imitation/`, `scripts/train_il.py` | LSTM behavioral cloning from real flights |
| RL | `soaring_rl/rl/`, `scripts/train_rl.py` | Recurrent PPO with BC warm start and curriculum |
| Evaluation | `soaring_rl/evaluation/`, `scripts/diagnostics.py` | Training plots, flight summaries, videos |
| Flight viewer | `viz/` | Browser viewer for flights and detected thermals |
| Thermal prediction | `thermal_prediction/` | Predicts thermal maps from ERA5 weather (separate, optional) |

## Install

Requires Python 3.10+ and [uv](https://github.com/astral-sh/uv).

```bash
uv sync --dev
uv run pytest
```

`pyproject.toml` pulls CUDA builds of torch on Linux and Windows. For a CPU-only machine
see [docs/development.md](docs/development.md).

## Quick start

Train and evaluate in the simulator. This works without the flight database, using the
BC checkpoint and normalizer committed under `checkpoints/bc/`:

```bash
# PPO with BC warm start and curriculum, starting at the easy level
uv run python scripts/train_rl.py --curriculum --curriculum-level easy --timesteps 5000000

# Plots and a flight video for a trained model
uv run python scripts/diagnostics.py --video-only --model checkpoints/ppo/best_model.zip
uv run tensorboard --logdir tensorboard_logs
```

The default reward (`--reward-mode energy`) pays for gaining height and closing distance.
The original reward is still available as `--reward-mode legacy`; see
[docs/environment.md](docs/environment.md#reward) for why it was replaced.

To retrain imitation learning, build the flight database first:

```bash
uv run python data.py download --airports seminole zephyrhills
uv run python scripts/train_il.py
uv run python scripts/train_e2e.py   # IL then RL in one run
```

## Project layout

```
data.py                 WeGlide download, thermal detection, export
soaring_rl/
  data/                 Flight loading, feature engineering, datasets, splits
  models/               LSTM policy
  imitation/            Behavioral cloning trainer, losses, metrics
  envs/                 SoaringEnv, glider dynamics, thermals, wind, task, wrappers
  rl/                   PPO trainer, curriculum, reward config
  evaluation/           Diagnostics and video rendering
scripts/                Training, diagnostics, weather and thermal-prediction CLIs
thermal_prediction/     ERA5-based thermal prediction pipeline
viz/                    Flight viewer (python viz/server.py)
checkpoints/            Committed BC and PPO checkpoints
tests/                  pytest suite
docs/                   Detailed documentation (media/ holds the README GIFs)
```

## Documentation

- [Simulation environment and reward](docs/environment.md)
- [Training reference: all CLI options and outputs](docs/training.md)
- [Training guide: step-by-step walkthrough](docs/training-guide.md)
- [Architecture: state, actions, networks, BC to PPO transfer](docs/architecture.md)
- [Data pipeline: WeGlide download, database schema, thermal detection, viewer](docs/data-pipeline.md)
- [Thermal prediction from weather data](docs/thermal-prediction.md)
- [Development: setup, tests, performance, future directions](docs/development.md)
- [Review of the repo and training pipeline (Dec 2026)](docs/review.md)
- [Experiment log: baseline vs challengers on a fixed test set](experiments/EXPERIMENTS.md)
- [Planning notes from earlier phases](docs/history/)

## License

MIT.
