# AGENTS.md

Guide for coding agents (and people) picking up this repository. Read this first; `CLAUDE.md`
points here.

## What this is

A reinforcement learning agent that flies a simulated ASK-21 glider round cross-country tasks
(triangles, out-and-returns, multi-turnpoint courses) and uses thermals to stay up. The
objective is to complete the circuit, using thermals as much as that needs.

The current agent flies a realistic sky: narrow thermals (Allen model, about 2 per km²) that
drift with the wind, seen only through a lagged, noisy variometer, a rough wind estimate and a
coarse 7 x 7 map of cloud cues (some clouds have no thermal, some thermals have no cloud). It
finishes 11 of 30 unseen realistic tasks; a scripted thermalling pilot finishes 4.

## Start here

| Need | Where |
|------|-------|
| The trained agent | `models/cloud_map_agent/` (`model.zip` + `config.json`, results in `sweep.csv`); `models/cloud_map_agent_course/` reads the same weights with course-frame wind inputs and does better in wind (phase 4 in `experiments/EXPERIMENTS.md`) |
| How to run, evaluate and retrain it | `models/README.md`, `README.md` (Quick start), `experiments/README.md` |
| Equations and principles | `docs/theory.md` |
| Every run, what worked and what did not | `experiments/EXPERIMENTS.md` |
| Environment API | `docs/environment.md` |
| Index of all docs | `docs/README.md` |

## Setup

```bash
uv sync --dev          # Python 3.10+, PyTorch, SB3, sb3-contrib, Gymnasium, Numba
uv run pytest          # 41 tests; the first run also compiles the Numba kernels
uv run ruff check .    # clean
```

`uv.lock` is git-ignored, so `uv sync` resolves fresh. `experiments/sweep_gifs.py` also needs
`ffmpeg` on the system. Training is CPU-bound: one `run.py` process does about 1,000 env steps per second, and
8 processes side by side (one per performance core) give about 6,700 in total on the
i7-13700F workstation; a GPU does not help these small MLPs. See `docs/benchmark.md`.

## Evaluate and reproduce

```bash
# final agent on 30 held-out realistic tasks (expect about 11 finished)
uv run python experiments/eval_model.py --model models/cloud_map_agent/model.zip \
    --config models/cloud_map_agent/config.json --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --out results/boss
```

Always pass the model's `config.json`: it sets the observation layout (egocentric features,
4-frame stack, wind inputs, 49-cell cloud map). Without it the shapes will not match.

Retraining the last two stages (r3 then f1) is in `README.md` under Quick start. The final
checkpoint is `f1` seed 1 at 250k steps, picked on validation seeds 25000 to 25049.

## How the code fits together

```
soaring_rl/envs/
  soaring_env.py      SoaringEnv: dynamics, task, reward, sensors (lift_sensor, wind_sensor), thermal_drift
  task_generator.py   TaskDistribution and the named sets: TRAIN, CURRICULUM, CURRICULUM_WIND, BOSS,
                      DENSITY_SWEEP, CONDITION_SWEEP, TEST_BUCKETS, REAL_BUCKETS
  clouds.py           noisy cloud cues and the egocentric 7 x 7 cloud map
  wrappers.py         EgocentricObservationWrapper(wind=, cloud_map=)
  glider_dynamics.py, thermal_model.py, wind_model.py   Numba-compiled physics
experiments/          run.py (training), eval_model.py, eval_suite.py, plots, GIFs (see experiments/README.md)
models/               committed agents
scripts/              the original BC then recurrent-PPO pipeline (still works, not the best agent)
data.py, viz/         WeGlide download, thermal detection, flight viewer
thermal_prediction/   optional thermal maps from ERA5 weather
```

Key facts:

- Reward (`reward_mode='energy'`, default): potential-based shaping on the glide-range surplus,
  Φ = (34 × height above the floor − distance to go) / 1000, reward 10 ΔΦ − 0.01 per second,
  plus 10 per turnpoint, 300 on finish and −100 on landing out. The glide ratio in Φ must match
  the glider (34); with 20 the agent undervalued height and generalised badly (phase 2).
- Action: `[bank_cmd, pitch_cmd]` in [−1, 1]; bank to ±60°, speed = best-L/D speed + 10 m/s × pitch_cmd.
- Episodes: dt 1 s, start at 1000 m, land out below 150 m.
- `experiments/run.py --init-model` with a wider observation copies the old input weights and
  zero-initialises the new ones (`widen_obs`), so the widened policy starts as the old one.

## Seeds (keep these apart)

Demos 0 to 199; phase 1 test 10000+; validation 20000+ (phase 1) and 25000 to 25049 (phase 3);
held-out phase 2 buckets 30000 + 1000 k; held-out realistic buckets 39000 + 1000 k. Never select
a checkpoint on a held-out bucket.

## Open problems

1. **Wind.** Completion falls from 19/30 in calm air to 6/30 at 2 m/s and 0 at 4 m/s. A
   fine-tune on windier tasks (`--level currwind`) did not fix it.
2. **Sparse skies.** Below 1 thermal per km² the agent finishes nothing; it has no search
   strategy when the cloud map is empty.
3. **Narrow thermals.** 100 m thermals: 0/30. It cannot centre them with the lagged vario.
4. **PPO fine-tunes are unstable.** Validation peaks within 250k to 500k steps and then falls;
   results also vary a lot between seeds. Keep every checkpoint and select on validation.
5. Thermals drift but do not grow and decay; time-varying mode exists but is untested.

## Conventions

- Log every run, including failures, in `experiments/EXPERIMENTS.md` with the command, seeds
  and numbers; compare on the fixed seeds above.
- One torch thread per process (`--threads 1`, the default).
- `experiments/results/`, `tensorboard_logs/`, `videos/`, `plots/` and periodic checkpoints
  are git-ignored; commit only final agents under `models/` (model.zip + config.json).
- README media lives in `docs/media/phase{1,2,3}/`.

## Original pipeline (kept for reference)

Behavioural cloning on 348 WeGlide flights (LSTM, 12D state), then recurrent PPO with a
13D observation via `scripts/train_e2e.py`, `train_il.py`, `train_rl.py`. Its checkpoints are
in `checkpoints/bc/` and `checkpoints/ppo/best_model.zip`. Known issue: the BC pitch label is a
climb-angle proxy while the env's pitch is a speed command, so pitch does not transfer. Docs:
`docs/architecture.md`, `docs/training.md`, `docs/training-guide.md`, `docs/data-pipeline.md`.
