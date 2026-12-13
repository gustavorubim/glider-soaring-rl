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

The current agent, `models/cloud_map_agent_fs8`, flies cross-country tasks of 50 to 200 km (1 to 3
turnpoints) in a realistic sky: thermals about 150 m in radius and about 2 per km², sized with the
Allen (2006) updraft model and drifting with the wind. It does not know where the thermals are. Like a
pilot, it has:

- **A vario:** the climb rate where it is, 2 s behind and with 0.15 m/s of noise.
- **A cloud map:** a coarse 7 x 7 grid around it (1.5 km cells, centres from 1.5 km behind to 7.5 km
  ahead and up to 4.5 km to each side) built from cloud cues. 30% of thermals have no cloud, each
  cloud is placed with about 400 m of error, its strength is a rough guess, and 30% more clouds mark
  no thermal at all.
- **A wind estimate:** the wind along and across the course to the next turnpoint, with an error of
  about 1 m/s that wanders over minutes.

It sees the last 8 seconds of these readings (8 stacked frames); the agents before it saw 4.

![Current agent (right) against cloud_map_agent_cap (left) on the same unseen task in 2 m/s wind](docs/media/frame_stack/gif_wind_2.gif)

### Benchmark

The held-out benchmark is 17 conditions of 30 unseen tasks each. It is split into a **core set** and a
**stress set** ([review](docs/task_review.md)):

- **Core set** (12 conditions, 360 tasks): conditions a pilot would fly these tasks in. This is the
  headline number.
- **Stress set** (5 conditions, 150 tasks): conditions that pair a task with a day it does not fit,
  reported separately. They are 0.25 and 0.12 thermals per km², 100 m thermals at 2 per km², 12 m/s of
  wind aloft and 300 km tasks.

All agents below were run on the same machine with the same seeds.

| Agent | Core, of 360 | Stress, of 150 | Notes |
|---|---|---|---|
| Scripted thermalling pilot | 91 | 1 | the demonstrator the first policy was warm-started from |
| `cloud_map_agent` | 132 | 8 | the phase 3 final agent |
| `cloud_map_agent_course` | 158 | 13 | same weights, wind read in the course frame |
| `cloud_map_agent_ft` | 185 | 19 | fine-tuned on harder skies; times out in wide thermals |
| `cloud_map_agent_cap` | 211 | 16 | fine-tuned with the potential capped at final glide |
| `cloud_map_agent_fs8` | 231 | 20 | `cloud_map_agent_cap` given 8 frames of history instead of 4, fine-tuned for 1M steps |
| **`cloud_map_agent_fs8` + route glide** | **241** | **20** | the same weights with `--speed-guidance route`: straight to the goal once the height covers the remaining route plus a reserve |

Paired on the same core tasks, `cloud_map_agent_fs8` finishes 113 that `cloud_map_agent` does not and
fails 14 that it finishes (sign test p = 2e-20). Against `cloud_map_agent_cap` the split is 61 to 41 on
core tasks (p = 0.06) and 74 to 50 on all 510 (p = 0.04); on 480 fresh validation tasks that played no
part in picking it, 74 to 34 (p < 0.001). On flights both finish it is as fast (33 km/h) and climbs as
much per km (36 m) as `cloud_map_agent_cap`, so the extra finishes are not bought with slower flying.
Its one clear loss is the realistic-sky (boss) condition: 19 against 23.

Tasks finished out of 30, by condition:

| Condition | Setting | Original | `_cap` (PR 12) | Current (`_fs8`) | Set |
|---|---|---|---|---|---|
| Realistic sky | 1.5 to 2.5 thermals per km², wind 0 to 3 m/s, 50 to 150 km | 13 | **23** | 19 | core |
| Thermal density | 2 per km² | 12 | 20 | **21** | core |
|  | 1 per km² | 3 | 7 | **8** | core |
|  | 0.5 per km² | 0 | 1 | **2** | core |
|  | 0.25 per km² | 0 | 1 | 1 | stress |
|  | 0.12 per km² | 0 | 0 | 0 | stress |
| Thermal radius | 100 m | 1 | 4 | 4 | stress |
|  | 250 m | 23 | **28** | 27 | core |
|  | 450 m | 24 | 28 | **30** | core |
| Wind at 10 m (about double aloft) | calm | 17 | 27 | **28** | core |
|  | 2 m/s | 7 | 19 | **23** | core |
|  | 4 m/s | 1 | 1 | **4** | core |
|  | 6 m/s | 0 | **1** | 0 | stress |
| Task length | 50 km | 15 | 22 | **26** | core |
|  | 100 km | 9 | 22 | 22 | core |
|  | 200 km | 8 | 13 | **21** | core |
|  | 300 km | 7 | 10 | **15** | stress |

![Held-out sweep: original agent, cloud_map_agent_cap and the current 8-frame agent](docs/media/frame_stack/sweep.png)

Two more held-out tasks where the 8-frame agent finishes and `cloud_map_agent_cap` does not (picked to show
the difference; on boss it goes the other way: 8 tasks only `cloud_map_agent_cap` finishes against 4):

![200 km task](docs/media/frame_stack/gif_km_200.gif)

![4 m/s wind](docs/media/frame_stack/gif_wind_4.gif)

The earlier condition GIFs show the original agent's behaviour, which the open problems below come from.

![Density: at 2 thermals per km² the agent uses 9 thermals and finishes; at 0.5 per km² it glides out without finding one](docs/media/phase3/density.gif)

![Wind: calm against 4 m/s at 10 m; circling in thermals carries the glider downwind, away from the course](docs/media/phase3/wind.gif)

What this says:

- **Realistic skies are mostly solved; sparse ones are not.** It finishes about two thirds of
  realistic-sky tasks and nearly all wide-thermal ones. Below 1 thermal per km² it rarely finds a climb: it does not
  search, and a cloud placed 400 m off a 150 m thermal is hard to use.
- **Strong wind is still the weakest point.** It finishes 28 of 30 calm tasks, 23 at 2 m/s and 4 at
  4 m/s. Reading the wind in the course frame (`cloud_map_agent_course`) fixed the inputs swinging
  while circling, but every climb still carries the glider downwind.
- **Long tasks.** It finishes 13 of 30 at 200 km. The fine-tuned agent without the cap does better
  there (18), and worse almost everywhere else.
- **Training is fragile.** PPO fine-tunes peak within about 1M steps and then grow cautious. Results
  also vary a lot between seeds. This agent is the best of several seeds, picked on validation
  tasks that include easy skies (EXPERIMENTS.md, "Capped potential").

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
    F1 --> P3["Phase 3 final agent (cloud_map_agent)<br/>132/360 core tasks"]
    P3 --> CF["Wind read in the course frame<br/>same weights (cloud_map_agent_course)"]
    CF --> CAP["PPO fine-tune on harder skies, potential capped at final glide<br/>checkpoint picked on 160 hard and easy validation tasks"]
    CAP --> CAPM["cloud_map_agent_cap<br/>211/360 core tasks"]
    CAPM --> FS8["8 stacked frames instead of 4 (older frames start at zero weight), PPO fine-tune<br/>checkpoint picked on 160 validation tasks, confirmed on 480 fresh ones"]
    FS8 --> FINAL["Current agent (cloud_map_agent_fs8)<br/>231/360 core tasks"]

    classDef data fill:#eef2f7,stroke:#7a8ca3,color:#1f2d3d
    classDef il fill:#fff2d6,stroke:#c9962b,color:#3d2c00
    classDef rl fill:#dff3e4,stroke:#3c8d57,color:#0f3a1e
    classDef result fill:#e3ecfb,stroke:#3b6fc4,color:#0d2a5c
    class WG,SIM,PILOT data
    class IL il
    class C5,X1,G4,R3,F1,CAP,FS8 rl
    class P3,CF,CAPM,FINAL result
```

Yellow: imitation learning. Green: reinforcement learning (PPO). The checkpoints are in
[models/](models/). Every run, including the ones that lost, is in the
[experiment log](experiments/EXPERIMENTS.md); the equations behind the simulator, sensors and
reward are in [docs/theory.md](docs/theory.md).

## Components

| Part | Where | What it does |
|------|-------|--------------|
| Data pipeline | `data.py` | Downloads WeGlide flights, detects thermals, stores them in SQLite |
| Simulator | `soaring_rl/envs/` | Gymnasium env: ASK-21 dynamics, thermal field, wind, tasks, sensors, cloud cues |
| Experiments | `experiments/` | Current training (`run.py`), evaluation, condition sweep, plots and GIFs |
| Trained models | `models/` | The current agent (`cloud_map_agent_fs8`), the earlier agents it was built from, and their configs |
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

## Faster task completion with a reserve

**On the current agent.** `cloud_map_agent_fs8` with `--speed-guidance route` finishes 241 of 360
core tasks against 231 without it: 10 timeouts become finishes and no task is lost (sign test
p = 0.002). Crashes are unchanged in every condition (102 core) and stress stays at 20 of 150. On
the 231 core tasks both finish it is 13.5% faster (32.8 to 38.0 km/h), circles 12 minutes less
and climbs less per km. The cost is arrival height: the median finish is at 542 m instead of
1,147 m, and the median lowest point 517 m instead of 674 m; time below 300 m is unchanged
(2,605 s in both).

![Held-out sweep with route glide guidance](docs/media/route_glide/sweep.png)

![Route glide guidance (right) finishes a 250 m-thermal task that the agent alone (left) times out on](docs/media/route_glide/gif_width_250m.gif)

**On `cloud_map_agent_cap` (PR 15, measured on a Mac):**

On the 360 core tasks, the published PPO weights with optional whole-route glide guidance
finished 222 tasks compared with 213 for PPO alone. On their 213 shared finishes they
arrived 25.9 minutes sooner on average and circled 7.4 minutes less. The glide rule
uses the current height, remaining waypoints, estimated wind and sailplane polar to decide
when to stop climbing. Set `--speed-guidance route` in `eval_model.py` or `eval_suite.py`.
The default experimental reserve is 300 m AGL. [Performance, clearance and flight replays](docs/speed-reserve-data/scorecard.md)

## Quick start

Run the current agent on 30 unseen tasks in the realistic sky, then on the core and stress sets:

```bash
uv run python experiments/eval_model.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out results/boss
uv run python experiments/eval_suite.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --episodes 30 --jobs 6 --set core --out results/sweep
uv run python experiments/eval_suite.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --episodes 30 --jobs 6 --set stress --out results/sweep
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
# cloud_map_agent_cap: course-frame wind, harder curriculum, wind-aware potential capped at final glide;
# the agent is ckpt/model_750000.zip of seed 1, picked with experiments/val_queue.py on 8 validation buckets
uv run python experiments/run.py --name cap --seed 1 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --level currhard \
    --init-model models/cloud_map_agent/model.zip --lr 1e-5 --ent-coef 0 --n-epochs 10 \
    --eval-level test:boss --timesteps 1000000 --eval-every 250000 --eval-episodes 4 --eval-seed-base 25000 --save-evals
# current agent: the same recipe from cloud_map_agent_cap with 8 stacked frames; --init-frame-stack 4 puts the
# old weights on the newest 4 frames and zeros on the older 4. The agent is ckpt/model_1000000.zip of seed 0.
uv run python experiments/run.py --name fs8 --seed 0 --algo mlp --obs ego --frame-stack 8 --init-frame-stack 4 \
    --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --level currhard \
    --init-model models/cloud_map_agent_cap/model.zip --lr 1e-5 --ent-coef 0 --n-epochs 10 \
    --eval-level test:boss --timesteps 1500000 --eval-every 250000 --eval-episodes 4 --eval-seed-base 25000 --save-evals
```

PPO here is not stable over long fine-tunes: validation peaked early and then fell in every
fine-tune tried, so keep every checkpoint and select on validation. Seeds also differ a lot: of 8
seeds of the 8-frame fine-tune, only seed 0 clearly beat `cloud_map_agent_cap`; the others matched it
or did worse.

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
models/                 Current agent and earlier agents (model.zip + config.json)
checkpoints/            BC checkpoint and normalizer, original PPO best model
scripts/                Original training, diagnostics, weather and thermal-prediction CLIs
thermal_prediction/     ERA5-based thermal prediction pipeline
viz/                    Flight viewer (python viz/server.py)
tests/                  pytest suite, including the realistic sky, the core/stress split and a committed agent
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
