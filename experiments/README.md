# Experiments

Scripts for the current pipeline: MLP PPO on egocentric, 4-frame observations with the energy
reward. Every run writes to `experiments/results/<name>/seed<k>/` (git-ignored), and every run
and result is logged in [EXPERIMENTS.md](EXPERIMENTS.md).

| Script | What it does |
|--------|--------------|
| `run.py` | Train one configuration for one seed, evaluating on fixed seeds every `--eval-every` steps. Writes `config.json`, `eval.csv`, `train.csv`, `summary.json`, `model.zip` and `ckpt/` |
| `eval_model.py` | Evaluate a saved model on fixed seeds of one level (`--config` sets the observation layout) |
| `eval_suite.py` | Evaluate one agent, or the scripted pilot (`--pilot`), on every held-out test bucket; writes `suite.csv` |
| `pilot_eval.py` | Score the scripted thermalling pilot with the same metrics as `eval_model.py` |
| `save_demos.py`, `pretrain_demos.py` | Record scripted-pilot flights and warm-start a PPO policy on them (phase 1) |
| `plot.py` | Learning curves and final metrics across runs and seeds |
| `plot_test.py` | Bar charts on the fixed 30-episode test set |
| `plot_suite.py` | Completion per test bucket with Wilson 95% intervals |
| `gif.py` | Flight GIF with one or more panels, from `--trajectories` output |
| `sweep_gifs.py` | The README condition-sweep GIFs from an `eval_suite.py` run (needs `ffmpeg`) |
| `thermal_use.py` | Count distinct thermals used per flight |

## Levels and seeds

`--level` (training) and `--eval-level` take a curriculum name (`easy`, `medium`, `hard`,
`expert`), an extra fixed level (`easy30`, `xl`, `xxl`), a task distribution (`gen`, `curr`,
`currwind`) or a held-out bucket `test:<name>`. The distributions and buckets live in
`soaring_rl/envs/task_generator.py`.

Seeds keep training, validation and test apart:

| Seeds | Use |
|-------|-----|
| 0 to 199 | scripted-pilot demonstrations |
| 10000+ | phase 1 test set (30 tasks) |
| 20000 to 20049, 25000 to 25049 | checkpoint selection (phase 1, phase 3) |
| 30000 + 1000 k | held-out bucket k of the phase 2 suite |
| 39000 + 1000 k | held-out realistic-sky buckets (boss 39000, dens_2 40000, ...) |

## Reproduce the final agent

The commands are in the main [README](../README.md#quick-start) and in
[models/README.md](../models/README.md). The chain is: general agent (`models/general_agent`)
then `r3` (realistic-sky curriculum, cloud-map inputs zero-initialised) then `f1` seed 1,
checkpoint 250k, picked on 50 validation tasks. PPO fine-tunes here peak early and then decline,
so keep every checkpoint (`ckpt/`) and select on validation.

Use one torch thread per process (`--threads 1`, the default); several processes with 4
threads each made evaluation 10 times slower.
