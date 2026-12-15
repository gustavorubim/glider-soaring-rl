# Soaring experiments

## Direct PPO and instrument robustness

The [direct pilot study](../docs/altair/README.md) compares instrument
inputs, three network widths and six simulator changes. Run these offline
after `uv sync --dev`, using a fresh alphanumeric name each time.

```bash
uv run python experiments/altair_repeat.py altairDemo --preview
uv run python experiments/altair_repeat.py altairFull --workers 6 --device cuda
```

The preview tests one 8,192-transition rollout, six optimization epochs
and a CPU reload in an isolated directory. The full run collects teacher
samples, distills actor and critic networks, trains all 21 policies,
rebuilds earlier managers and control rows, scores and renders the study.
The additional [forecast comparison](../docs/altair/README.md#which-tasks-belong-in-the-benchmark)
uses archived Stride preflight estimates for both packaged pilots. It
reports the weather screen, stricter selection at 60 km and the same
stricter dates with forecast-sized tasks as separate comparisons.
Use `--device cpu` on either command when CUDA is unavailable. Worker count
also controls concurrent GPU contexts. Reduce it if memory is limited.
The published study reused the verified Stride references. Full repeats
regenerate those local checkpoints. Platform and GPU differences can
affect numerical results. Files stay under
`experiments/results/season-repeats/<name>/`.

## Strategic transfer and preflight risk

[Compare the four matched PPO recipes and both packaged pilots](../docs/stride/README.md).
After `uv sync --dev`, use a fresh alphanumeric directory name for each repeat.

```bash
uv run python experiments/stride_repeat.py strideDemo --preview
uv run python experiments/stride_repeat.py strideFull --workers 8
```

The preview refits the distance policies from archived development rows,
regenerates all declarations and runs one physical flight. The full run
trains the original strategic policy and all three variants from scratch
for three seeds, fits six planners, audits the results and renders the
figures. The original study reused the existing verified Strategic PPO
weights. All required weather inputs are in the repository. Look in
`experiments/results/season-repeats/<name>/docs/stride/` for the outputs.

## Horizon v2 and strategic control

The [four-part comparison](../docs/venture/README.md) uses two weather
draws per launch date, a privileged feasibility reference, checkpoint
selection and a slower strategic controller on the same motor. Start with
`uv sync --dev` and use a fresh alphanumeric name for each run.

```bash
uv run python experiments/venture_repeat.py ventureDemo --preview
uv run python experiments/venture_repeat.py ventureFull --workers 6
```

The preview rebuilds the preflight model and viewer from the archived
grids and 140 earlier development flights, then flies a single baseline
task. The full run trains six policies, saves four checkpoints each, scores
the [frozen panels](../docs/venture/protocol.md) and generates the plots.
Look under `experiments/results/season-repeats/<name>/docs/venture/`.
Both commands work offline. The separate archive acquisition script needs
network access, pyproj, numcodecs and netCDF4. It writes to the study
directory and is unnecessary for a repeat.

## Regional preflight and recurrent training

The [Horizon comparison](../docs/horizon/README.md) holds the weather field
fixed across changed task distances and uses a later forecast cycle for
simulation. The following commands use the archived grids offline. Use a
fresh alphanumeric name each time, after `uv sync --dev`.

```bash
uv run python experiments/horizon_repeat.py horizonDemo --preview
uv run python experiments/horizon_repeat.py horizonFull --workers 6
```

The preview runs one physical flight, refits the planner from 140 archived
development flights and builds the offline map. The complete run also
recreates those flights, trains both recurrent recipes with three seeds
and evaluates all checkpoints. Each command copies the inputs and source
to `experiments/results/season-repeats/<name>/`. Open the generated
`docs/horizon/preflight.html` in that copy. The internal stage scripts
use the current checkout's paths. Run the wrapper for independent repeats.

## Seasonal forecast benchmark

Use this [Florida study](../docs/season/README.md) to measure the two packaged
pilots and ten training recipes on tasks declared from forecasts. Keep challenge,
stress and legacy flights separate from the primary result. Reproduce the
calendar or the complete study with a fresh alphanumeric name for each invocation.

```bash
uv run python experiments/season_repeat.py preview --preview
uv run python experiments/season_repeat.py study01 --workers 12
```

Each command makes an isolated copy under `experiments/results/season-repeats/`
and uses the archived forecast inputs offline. The complete study trains 30
checkpoints. Its reports and figures go under `<name>/docs/season/`. The internal
stage scripts write to the report directory of the checkout they run in.
Use the wrapper to avoid overwriting published results.

## Active training and comparison workflow

Run these commands from the repository root after `uv sync --dev`.
The [two packaged pilots](../models/README.md) are always included in a paired
comparison. Training writes new checkpoints and never replaces either reference.

| `train --strategy` | New policy inputs | Action and initialization |
|---|---|---|
| `autonomous` | Eight 88-channel frames with the optional feature groups masked | Full bank and speed at 1 Hz, random initialization |
| `cockpit` | Eight frames of 107 visual cockpit channels plus seven weather and declaration values | Full bank and speed at 1 Hz, random initialization |
| `residual` (default) | Current 107-channel cockpit, two PPO commands and seven weather and declaration values | A new policy adjusts frozen 1 Hz PPO every four seconds |

The seven values are forecast east and north wind, boundary layer depth, cloud
fraction, heating, declared distance and time budget. Direct training uses
the same compact network recipes for comparisons. The release PPO checkpoint
has its own [original training recipe](../docs/full-pilot/README.md).

```bash
uv run python experiments/pilots.py train --run rich --strategy cockpit --algorithms ppo sac recurrent-ppo td3 --seeds 1 2 3
uv run python experiments/pilots.py train --run basic --strategy autonomous --algorithms ppo sac recurrent-ppo td3 --seeds 1 2 3
uv run python experiments/pilots.py compare --runs basic rich --panel validation --out view-validation
uv run python experiments/pilots.py train --run adjustments --strategy residual --algorithms sac sac-balanced sac-recovery sac-both ppo ppo-manager --seeds 1 2 3
uv run python experiments/pilots.py compare --runs adjustments --panel validation --out adjustment-validation
```

- `sac-balanced` mixes uniform and event-balanced replay, `sac-recovery`
  adds low starts to uniform SAC, and `sac-both` combines both changes.
  `ppo-manager` is residual-only and changes turn gain and speed every 32 s.
  Recurrent PPO retains LSTM state within each flight only.
- The default budget is 131,072 nominal flight seconds per algorithm and seed.
  Direct control uses one decision per second. Residual control has fewer
  decisions under the same nominal flight budget. Actual seconds, training
  updates, replay counts and hashes are in each run's `run.json`. Use
  `--seconds 8192 --seeds 1` for a quick wiring check. Use `--workers`
  to set local processes, each with one Torch thread.
- IDs 0–2999 map to separate million-seed blocks beginning at
  400000000 + ID × 1000000. Match IDs across methods. Only development
  weather is sampled for training. The demo panel has two separate starts,
  validation has 16 starts on one date, confirmation (`confirm`) has 28
  new starts on development dates, and `test` replays 48 starts on two
  test dates. The test panel has already informed research decisions.
  Use fresh held-out dates before promotion.
- Outputs live in ignored `experiments/results/pilots/<name>/`. The
  comparison verifies checkpoint and observation contracts, then writes
  `lock.json`, `flights.csv` and `scores.json`. Count physical finishes,
  finishes above the 300 m reserve throughout, 150 m floor exits and
  timeouts. Compare course speed and circling on shared finishes only.
  The [study report](../docs/day-study/README.md) explains the limitations.

## Historical recipes and checkpoints

The following sections reproduce earlier studies and release models.

## Train an autonomous pilot

Use the [pilot observation pipeline](../docs/autonomous/README.md) to compare instrument groups
with PPO controlling bank and speed for the entire flight. The [autonomous pilot](../models/autonomous_pilot/)
is the default for `eval_model.py` and `eval_suite.py`. Use `--agent completion` for the assisted pilot.
The [thermal skills study](../docs/thermal-skills/README.md) compares new inputs over three training seeds.

The [curriculum and reward study](../docs/reserve-study/README.md) covers staged recovery
starts, weak-lift departures and a height buffer with paired held-out flights.

The [counterfactual flight study](../docs/fork-flights/README.md) compares five
alternatives from identical thermal encounters, then evaluates three autonomous
learning methods and a matched practice control across three seeds.

## Train with prediction and MacCready supervision

The [predictive training recipe](../docs/predictive/README.md#reproduce)
covers data generation, three paired PPO seeds, frozen scoring, MC probes,
historical weather transfer and scored replays. The experiment runs all four
training methods with the same cockpit features. See the [predeclared
selection criteria](../docs/predictive/protocol.md).

## Compare cockpit observations

Follow the [cockpit study commands](../docs/cockpit-study/README.md#reproduce)
for a matched comparison of instrument packets, MacCready, thermal centering,
clouds, wind estimation and stochastic speed planning. The calculators are
observation features. PPO retains both actions. The [packet contract](../docs/cockpit-study/instruments.md)
documents the separate XCSoar simulation fixture and native polar check.

## Train and score the release agents

Use the named profiles and the fixed panel runner in the [project README](../README.md).
The runner writes one physical flight record per start, a paired comparison, a condition breakdown
and hashes of the models, code and weather catalogue. It can resume interrupted runs in the same
output directory with the same inputs. Use a separate directory for each candidate revision.

To train the eight-frame policy from its packaged four-frame parent on the current simulator:

```bash
uv run python experiments/run.py --name fs8 --seed 0 --algo mlp --obs ego --frame-stack 8 --ego-wind --cloud-map \
    --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --init-model models/cloud_map_agent_cap/model.zip \
    --init-frame-stack 4 --level currhard --eval-level test:boss --n-envs 4 --n-steps 2048 --batch-size 256 \
    --n-epochs 10 --clip-range 0.2 --gamma 0.995 --gae-lambda 0.95 --lr 1e-5 --ent-coef 0 \
    --timesteps 1500000 --eval-every 250000 --eval-episodes 4 --eval-seed-base 25000 --save-evals
```

The shipped parent and eight-frame checkpoint were trained on the earlier simulator. The selected
eight-frame checkpoint was the 1M-step save. Use the separate validation blocks recorded in its
[config](../models/cloud_map_agent_fs8/config.json) when selecting a new checkpoint.
For the two-stage clearance fine-tune, see the [original commands and lineage](../models/overnight_general_candidate/reproduce-selected.md).

### Earlier r3, f1 and capped stages

From a clean output directory, these commands train through the three historical checkpoint milestones.
All stages use four environments, 2,048 steps per rollout per environment, ten PPO epochs
and clipping at 0.2. Scores and weights depend on the simulator revision and runtime.
On this branch the checkpoints fly with the revised dynamics and deadline.

> **These commands do not reliably reproduce the shipped agents.** The chain is very sensitive to the
> seed and the runtime. Rerun from a clean directory on the workstation that trained it, the first
> stage (r3, seed 0) finished 2 of 20 validation tasks at 1M steps. The original run recorded 8 of 20,
> and its seeds 1 and 2 recorded 2 and 6. A clean retrain through the capped stage on the revised
> simulator (PR 14) finished 2 of 360 core tasks. The committed checkpoints under `models/` are the
> reference. To build on them, fine-tune from a shipped checkpoint, train several seeds, keep every
> checkpoint and select on the validation seeds, as every gain in `EXPERIMENTS.md` was found.
>
> Evaluations of the same checkpoint also differ by a few tasks between machines. On identical core
> tasks, the `completion` profile finished 227 of 360 on the release Mac and 220 on the Windows
> workstation (217 against 220 without guidance). Compare agents on one machine.

```bash
out=experiments/results/retrain
uv run python experiments/run.py --out "$out" --name r3 --seed 0 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --energy-ld 34 --init-model models/general_agent/model.zip --level curr --eval-level test:boss \
    --n-envs 4 --n-steps 2048 --n-epochs 10 --clip-range 0.2 --batch-size 256 --ent-coef 0.005 \
    --lr 1e-4 --timesteps 1000000 --eval-every 250000 --eval-episodes 20 --eval-seed-base 25000 --save-evals
uv run python experiments/run.py --out "$out" --name f1 --seed 1 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --energy-ld 34 --init-model "$out/r3/seed0/ckpt/model_1000000.zip" --level curr --eval-level test:boss \
    --n-envs 4 --n-steps 2048 --n-epochs 10 --clip-range 0.2 --batch-size 256 --ent-coef 0.005 \
    --lr 1e-4 --timesteps 250000 --eval-every 250000 --eval-episodes 20 --eval-seed-base 25000 --save-evals
uv run python experiments/run.py --out "$out" --name cap --seed 1 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --level currhard --eval-level test:boss \
    --init-model "$out/f1/seed1/ckpt/model_250000.zip" --n-envs 4 --n-steps 2048 --n-epochs 10 \
    --clip-range 0.2 --batch-size 256 --lr 1e-5 --ent-coef 0 --timesteps 750000 \
    --eval-every 250000 --eval-episodes 4 --eval-seed-base 25000 --save-evals
```

The last selected checkpoint is `$out/cap/seed1/ckpt/model_750000.zip`. To repeat
only the capped stage from the published parent, use `models/cloud_map_agent/model.zip`
as its initialization. The saved configurations record the optimizer and reward settings.

## Earlier experiment tools

The original cloud-map experiments used MLP PPO on four egocentric frames with an energy reward. Every run writes to `experiments/results/<name>/seed<k>/` (git-ignored), and every run
and result is logged in [EXPERIMENTS.md](EXPERIMENTS.md).

| Script | What it does |
|--------|--------------|
| `run.py` | Train one configuration for one seed, evaluating on fixed seeds every `--eval-every` steps. Writes `config.json`, `eval.csv`, `train.csv`, `summary.json`, `model.zip` and `ckpt/`. MLP runs fly on the CPU and update on the GPU when there is one; `--update-device cpu` keeps everything on the CPU |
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

## Reproduce the phase 3 agent

The commands are in [Earlier r3, f1 and capped stages](#earlier-r3-f1-and-capped-stages) and in
[models/README.md](../models/README.md). The chain is: general agent (`models/general_agent`)
then `r3` (realistic-sky curriculum, cloud-map inputs zero-initialised) then `f1` seed 1,
checkpoint 250k, picked on 50 validation tasks. PPO fine-tunes here peak early and then decline,
so keep every checkpoint (`ckpt/`) and select on validation.

Use one torch thread per process (`--threads 1`, the default); several processes with 4
threads each made evaluation 10 times slower.

## Speed and reserve experiment

The speed study measures elapsed course time, sustained circling, straight-on-course
time and exposure below 300 m AGL. It uses the published capped policy as the baseline.
Optional `--speed-guidance final` checks the last glide. The `route` setting checks the full remaining
course. The `cruise` variant adds an altitude-band cruise to the final-glide check. Omitting the setting
runs the original policy. A trained run's config can also store `speed_guidance`.

From the repository root, replay 30 nominal tasks with the full-route controller:

```bash
uv run python experiments/speed_eval.py --model models/cloud_map_agent_cap/model.zip \
    --config models/cloud_map_agent_cap/config.json --mode route --bucket boss \
    --first-seed 39000 --episodes 30 --out experiments/results/route-boss.csv
```

The default reserve is 150 m above the 150 m floor. To try a 500 m AGL target, add
`--reserve-margin 350`. This changes both the guidance budget and the clearance measurement.

For trajectory files or a multi-bucket suite, use `eval_model.py` or `eval_suite.py`
with `--speed-guidance route`. Use a distinct output directory for each policy and mode.
The [experiment log](EXPERIMENTS.md#speed-with-a-ground-clearance-reserve) gives the
training commands, selection checks and test seeds.
