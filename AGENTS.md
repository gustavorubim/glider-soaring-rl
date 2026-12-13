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
finishes 19 of 30 unseen realistic (boss) tasks and 231 of 360 tasks on the 12 realistic
held-out buckets (the core set); a scripted thermalling pilot finishes 4 and 91.

## Start here

| Need | Where |
|------|-------|
| The trained agent | `models/cloud_map_agent_fs8/` (`model.zip` + `config.json`, results in `sweep.csv`). The earlier agents (`cloud_map_agent`, `_course`, `_ft`, `_cap`) are kept for comparison; `models/README.md` lists them |
| Which test tasks count, and why | `docs/task_review.md` (core and stress sets) |
| How to run, evaluate and retrain it | `models/README.md`, `README.md` (Quick start), `experiments/README.md` |
| Equations and principles | `docs/theory.md` |
| Every run, what worked and what did not | `experiments/EXPERIMENTS.md` |
| Environment API | `docs/environment.md` |
| Index of all docs | `docs/README.md` |

## Setup

```bash
uv sync --dev          # Python 3.10+, PyTorch, SB3, sb3-contrib, Gymnasium, Numba
uv run pytest          # 53 tests; the first run also compiles the Numba kernels
uv run ruff check .    # clean
```

`uv.lock` is git-ignored, so `uv sync` resolves fresh. `experiments/sweep_gifs.py` also needs
`ffmpeg` on the system. Training is CPU-bound: one `run.py` process does about 1,000 env steps per second, and
8 processes side by side (one per performance core) give about 6,700 in total on the
i7-13700F workstation; a GPU does not help these small MLPs. See `docs/benchmark.md`.

## Evaluate and reproduce

```bash
# current agent on the held-out benchmark: 12 realistic buckets (expect about 231 of 360),
# then the 5 stress buckets (expect about 20 of 150)
uv run python experiments/eval_suite.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --episodes 30 --set core --out results/core
uv run python experiments/eval_suite.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --episodes 30 --set stress --out results/stress
# with whole-route glide guidance (expect about 241 of 360 core, 20 of 150 stress)
uv run python experiments/eval_suite.py --model models/cloud_map_agent_fs8/model.zip \
    --config models/cloud_map_agent_fs8/config.json --episodes 30 --set core --speed-guidance route --out results/core_route
```

Always pass the model's `config.json`: it sets the observation layout (egocentric features,
frame stack (8 for the current agent, 4 for the earlier ones), wind inputs, 49-cell cloud map). Without it the shapes will not match.

Retraining is in `README.md` under Quick start. The current agent is run `o55_fs8` seed 0 at 1M
steps: `cloud_map_agent_cap` widened to 8 stacked frames (`--frame-stack 8 --init-frame-stack 4`)
and fine-tuned with the same recipe. `cloud_map_agent_cap` is run `o25_cap0` seed 1 at 750k
steps, a fine-tune of `cloud_map_agent` with `--wind-frame course --energy-wind --phi-cap 0
--level currhard`. Both were picked with `experiments/val_queue.py` on 8 validation buckets (the six
hard ones plus width_450m and km_200, 20 tasks each, seeds 100000 + 1000 k); every checkpoint of
every run was scored the same way. The 8-frame agent was then confirmed on 480 fresh validation
tasks (seeds 200000 + 1000 k and 300000 + 1000 k): 247 against 207, paired sign test p < 0.001. Report results as core / stress (`docs/task_review.md`):
core is the 12 realistic buckets, stress is dens_0.25, dens_0.12, width_100m, wind_6 and km_300.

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
  `--init-frame-stack N` does the same for a deeper frame stack (`deepen_stack`): the old
  weights go to the newest N frames and the older frames start at zero.

## Seeds (keep these apart)

Demos 0 to 199; phase 1 test 10000+; validation 20000+ (phase 1), 25000 to 25049 (phase 3),
100000 + 1000 k, 200000 + 1000 k and 300000 + 1000 k (8-bucket validation, phase 4 on); held-out sweep buckets
30000 + 1000 k; held-out realistic boss 39000 + 1000 k. Never select a checkpoint on a held-out
bucket.

## Open problems

1. **Strong wind.** Course-frame wind inputs, the wind-aware potential and 8 frames of history
   lifted 2 m/s wind from 7/30 to 23/30, but 4 m/s (about 8 m/s aloft) is still 4/30.
2. **Sparse skies.** At 0.5 thermals per km² the agent finishes 2/30, and 1/30 below that; it has
   no search strategy when the cloud map is empty. The thinnest densities are in the stress set
   because the task is not shortened for a weak day.
3. **Narrow thermals.** 100 m thermals: 4/30. It cannot centre them with the lagged vario; 8 frames of history
   instead of 4 did not change this.
   (Stress set: 100 m thermals at 2 per km² is not a realistic pairing.)
4. **PPO fine-tunes are unstable.** Validation peaks within 250k to 1M steps and then falls;
   results also vary a lot between seeds (of the 8-frame fine-tune, one seed in eight clearly
   beat its starting point). Keep every checkpoint and select on validation.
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
