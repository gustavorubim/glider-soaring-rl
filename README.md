# Glider Soaring RL

Reinforcement learning for autonomous cross-country soaring. A simulated ASK-21 glider learns
to fly tasks of up to a few hundred kilometres by finding and climbing in thermals it cannot see
directly: like a pilot, it has a vario, cloud cues and a rough wind estimate. Training is PPO in a
Numba-accelerated Gymnasium simulator whose thermals are calibrated to real flights from WeGlide
and to the Allen (2006) updraft model.

```mermaid
flowchart LR
    WG["WeGlide flights"] --> DB[("fl_weglide.sqlite")]
    DB -->|"thermal sizes and strengths"| ENV["SoaringEnv<br/>glider, thermals, wind, tasks,<br/>vario, cloud cues, wind estimate"]
    ENV --> PPO["PPO (MLP, egocentric frames)<br/>warm start from a scripted pilot"]
    PPO --> M["models/"]
    M --> EVAL["Condition sweep, plots, GIFs"]
    DB --> BC["Behavioural cloning<br/>(original pipeline)"]
    DB --> TP["Thermal prediction<br/>(ERA5 + U-Net, optional)"]
```

## The agent

The final agent flies cross-country tasks of 50 to 150 km (1 to 3 turnpoints) in a realistic sky:
thermals about 150 m in radius and about 2 per km², sized with the Allen (2006) updraft model,
drifting with the wind. It does not know where the thermals are. Like a pilot, it has:

- **A vario:** the climb rate where it is, 2 s behind and with 0.15 m/s of noise.
- **A cloud map:** a coarse 7 x 7 grid around it (1.5 km cells, centres from 1.5 km behind to 7.5 km
  ahead and up to 4.5 km to each side) built
  from cloud cues. 30% of thermals have no cloud, each cloud is placed with about 400 m of error,
  its strength is a rough guess, and 30% more clouds mark no thermal at all.
- **A wind estimate:** the wind at its height, with an error of about 1 m/s that wanders over minutes.

![Final agent in the realistic sky: 13 thermals on a 103 km task, climbing 3.9 km in total](docs/media/phase3/boss.gif)

### Across conditions

Each condition changes one thing from the realistic sky, with density fixed at 2 per km² where it
is not the thing being changed. Every row is 30 tasks the agent never saw in training or
checkpoint selection.

| Condition | Setting | Finished | Mean progress |
|---|---|---|---|
| Realistic sky | 1.5 to 2.5 thermals per km², wind 0 to 3 m/s, 50 to 150 km | 11 / 30 | 61% |
| Thermal density | 2 per km² | 10 / 30 | 66% |
| | 1 per km² | 3 / 30 | 49% |
| | 0.5 per km² | 0 / 30 | 35% |
| | 0.25 per km² | 0 / 30 | 33% |
| | 0.12 per km² | 0 / 30 | 29% |
| Thermal radius | 100 m | 0 / 30 | 32% |
| | 250 m | 23 / 30 | 93% |
| | 450 m | 21 / 30 | 96% |
| Wind at 10 m (about double at 1000 m) | calm | 19 / 30 | 86% |
| | 2 m/s | 6 / 30 | 67% |
| | 4 m/s | 0 / 30 | 33% |
| | 6 m/s | 0 / 30 | 23% |
| Task length | 50 km | 14 / 30 | 81% |
| | 100 km | 10 / 30 | 69% |
| | 200 km | 7 / 30 | 55% |
| | 300 km | 6 / 30 | 54% |

[The same results with 95% intervals, metres climbed and time circling](docs/media/phase3/sweep.png).

In each GIF the left panel is a typical finished flight in the easier condition, and the right
panel is the median flight (by progress) in the harder one.

![Density: at 2 thermals per km² the agent uses 9 thermals and finishes; at 0.5 per km² it glides out without finding one](docs/media/phase3/density.gif)

![Thermal width: with 250 m thermals the agent climbs in 17 and finishes; with 100 m thermals its median flight never climbs](docs/media/phase3/width.gif)

![Wind: calm against 4 m/s at 10 m; circling in thermals carries the glider downwind, away from the course](docs/media/phase3/wind.gif)

![Task length: a 50 km task finished with 3 thermals; the median 300 km flight climbs in 14 thermals and lands out at 47% of the course](docs/media/phase3/length.gif)

What this says:

- **It survives a realistic sky, but not a sparse one.** It finishes about a third of realistic
  tasks and most tasks with wider thermals. Below 1 thermal per km² it rarely finds a climb. It
  glides along the course instead of searching, and at 0.5 per km² its median flight uses no thermal.
- **Narrow thermals are the hardest single change.** At 100 m radius it almost never climbs. The
  realistic 150 m is close to that edge, and 250 m thermals turn it into a reliable pilot.
- **Wind is its weakest point.** It finishes 19 of 30 calm tasks, 6 at 2 m/s and none at 4 m/s.
  On its parent model, exact wind, no drift and no gusts each changed little on windy tasks, while
  calming the same tasks did; so it is the wind itself. Each climb carries the glider downwind, and
  its windy flights end far off the course line.

### Wind inputs in the course frame

Reading the wind relative to the course to the next turnpoint instead of the heading (same weights,
no retraining; `models/cloud_map_agent_course/`) keeps the wind inputs steady while circling. On the
held-out sweep it finishes 171 of 510 tasks against 140 (both run on the same machine), with the largest
gains in wind (2 m/s: 7 to 13 of 30) and on long tasks. Details in
[experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md#phase-4-wind-inputs-in-the-course-frame-december-2026).

![Held-out sweep, final agent against course-frame wind](docs/media/wind_course/sweep.png)

### How the final policy is built

Only the first step is imitation learning. Everything after it is PPO, each stage starting from the
checkpoint before it. Real WeGlide flights set the simulator's thermal sizes and strengths; the
behavioural cloning on real flights (the original baseline) is not part of the final policy.

```mermaid
flowchart TD
    WG["WeGlide flights"] -->|"thermal sizes and strengths"| SIM["SoaringEnv simulator"]
    SIM --> PILOT["Scripted thermalling pilot<br/>200 demo flights, 140 finish"]
    PILOT --> IL["Supervised warm start<br/>actor: MSE on pilot actions<br/>critic: discounted returns"]
    IL --> C5["PPO on the 3 x 15 km triangle<br/>exact lift at the glider"]
    C5 --> X1["PPO fine-tune on the 3 x 50 km triangle"]
    X1 --> G4["PPO on random tasks, 30 to 200 km<br/>height valued at L/D 34, exact wind added to observations"]
    G4 --> R3["PPO on a realistic-sky curriculum<br/>cloud map added (zero-initialised inputs), vario, wind estimate<br/>thermals 450 m down to 150 m, busy to sparse, drifting with the wind"]
    R3 --> F1["PPO fine-tune on the same curriculum<br/>checkpoint picked on 50 realistic-sky validation tasks: 26/50"]
    F1 --> FINAL["Final agent<br/>11/30 unseen realistic-sky tasks"]

    classDef data fill:#eef2f7,stroke:#7a8ca3,color:#1f2d3d
    classDef il fill:#fff2d6,stroke:#c9962b,color:#3d2c00
    classDef rl fill:#dff3e4,stroke:#3c8d57,color:#0f3a1e
    classDef result fill:#e3ecfb,stroke:#3b6fc4,color:#0d2a5c
    class WG,SIM,PILOT data
    class IL il
    class C5,X1,G4,R3,F1 rl
    class FINAL result
```

Yellow: imitation learning. Green: reinforcement learning (PPO). The checkpoint is in
[models/cloud_map_agent](models/). Every run, including the ones that lost, is in the
[experiment log](experiments/EXPERIMENTS.md); the equations behind the simulator, sensors and
reward are in [docs/theory.md](docs/theory.md).

## Components

| Part | Where | What it does |
|------|-------|--------------|
| Data pipeline | `data.py` | Downloads WeGlide flights, detects thermals, stores them in SQLite |
| Simulator | `soaring_rl/envs/` | Gymnasium env: ASK-21 dynamics, thermal field, wind, tasks, sensors, cloud cues |
| Experiments | `experiments/` | Current training (`run.py`), evaluation, condition sweep, plots and GIFs |
| Trained models | `models/` | The final agent and the earlier general agent, with their configs |
| Imitation learning | `soaring_rl/imitation/`, `scripts/train_il.py` | LSTM behavioral cloning from real flights |
| Original RL | `soaring_rl/rl/`, `scripts/train_rl.py` | Recurrent PPO with BC warm start and curriculum |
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

Run the final agent on 30 unseen tasks in the realistic sky, then the whole condition sweep:

```bash
uv run python experiments/eval_model.py --model models/cloud_map_agent/model.zip \
    --config models/cloud_map_agent/config.json --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out results/boss
uv run python experiments/eval_suite.py --model models/cloud_map_agent/model.zip \
    --config models/cloud_map_agent/config.json --episodes 30 --out results/sweep \
    --buckets boss dens_1 dens_0.5 width_100m wind_2 wind_4 km_200
```

[models/README.md](models/README.md) lists every bucket and the GIF command. To train the last two
stages again (CPU is enough: about 700 steps per second per run on 4 cores):

```bash
# realistic-sky curriculum from the general agent; the cloud-map inputs start at zero weight
uv run python experiments/run.py --name r3 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --energy-ld 34 --init-model models/general_agent/model.zip --level curr --eval-level test:boss \
    --lr 1e-4 --timesteps 1000000 --eval-every 250000 --eval-episodes 20 --eval-seed-base 25000
# fine-tune, then pick the checkpoint on 50 validation tasks (seeds 25000 to 25049)
uv run python experiments/run.py --name f1 --seed 1 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --energy-ld 34 --init-model experiments/results/r3/seed0/ckpt/model_1000000.zip --level curr \
    --eval-level test:boss --lr 1e-4 --timesteps 1000000 --eval-every 250000 --eval-episodes 20 --eval-seed-base 25000
```

PPO here is not stable over long fine-tunes: validation peaked early and then fell in every
fine-tune tried, so keep every checkpoint and select on validation.

The original pipeline (behavioural cloning on WeGlide flights, then recurrent PPO) is still
available through `scripts/`. It works without the flight database, using the BC checkpoint
and normalizer committed under `checkpoints/bc/`:

```bash
uv run python scripts/train_rl.py --curriculum --curriculum-level easy --timesteps 5000000
uv run python scripts/diagnostics.py --video-only --model checkpoints/ppo/best_model.zip
```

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
  models/               LSTM policy (original pipeline)
  imitation/            Behavioral cloning trainer, losses, metrics
  envs/                 SoaringEnv, glider dynamics, thermals, wind, tasks, sensors, cloud cues, wrappers
  rl/                   Original PPO trainer, curriculum, reward config
  evaluation/           Diagnostics and video rendering
experiments/            Current training and evaluation: run.py, eval_model.py, eval_suite.py,
                        sweep_gifs.py, gif.py, plots, EXPERIMENTS.md (results/ is git-ignored)
models/                 Final agent and earlier general agent (model.zip + config.json)
checkpoints/            BC checkpoint and normalizer, original PPO best model
scripts/                Original training, diagnostics, weather and thermal-prediction CLIs
thermal_prediction/     ERA5-based thermal prediction pipeline
viz/                    Flight viewer (python viz/server.py)
tests/                  pytest suite, including the realistic sky and the committed final agent
AGENTS.md               Guide for coding agents picking up the repo (CLAUDE.md points to it)
docs/                   Documentation, equations and principles (media/ holds the README GIFs)
```

## Documentation

[docs/README.md](docs/README.md) indexes every page. A coding agent (or a new contributor) should start with
[AGENTS.md](AGENTS.md), a one-page guide to the current model, setup, seeds and open problems. The main pages:

- [Equations and principles: dynamics, wind, thermals and their realism, sensors, cloud map, reward, learning](docs/theory.md)
- [Trained models and how to run them](models/README.md)
- [Simulation environment and reward](docs/environment.md)
- [Experiment scripts, levels and seeds](experiments/README.md)
- [Original pipeline: training CLI reference](docs/training.md), [walkthrough](docs/training-guide.md) and [architecture](docs/architecture.md)
- [Data pipeline: WeGlide download, database schema, thermal detection, viewer](docs/data-pipeline.md)
- [Thermal prediction from weather data](docs/thermal-prediction.md)
- [Development: setup, tests, performance, future directions](docs/development.md)
- [Review of the repo and training pipeline (Dec 2026)](docs/review.md)
- [Experiment log: every run, wins and losses, test protocol](experiments/EXPERIMENTS.md)
- [Planning notes from earlier phases](docs/history/)

## License

MIT.
