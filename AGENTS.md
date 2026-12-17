# Working on Glider Soaring RL

## The goal

Train an agent with reinforcement learning that flies cross-country well in most conditions an
ordinary glider pilot would fly in, using only what that pilot has: cockpit instruments, plus
weather data pulled over a satellite link. It is never told where the thermals are.

**The [roadmap](docs/roadmap.md) sets the order of work.** The priority is honest inputs and strong
flying performance. XCSoar and Raspberry Pi 5 deployment come later. Until then, keep networks
small and assume one decision every 1 to 10 seconds.

Rules for new pilots:

- **Inputs.** Every input must come from an instrument or a weather feed, with its age, errors and
  dropouts. The 7 × 7 cloud map and the simulated variometer use the simulator's true lift. Keep them
  for comparisons with old pilots only. The true sky may be used for rewards, teachers and critics
  during training, never as a pilot input.
- **Reward.** Set every reward option explicitly. `SoaringEnv` defaults to `energy_ld=20`, no cap and no
  wind, a known bad setup that the day, season, horizon, stride, altair and relay studies used by accident.
- **Evidence.** The 2025 and 2026 test dates and the 2022 confirmation dates are used up. Confirm gains on new dates, with at
  least 5 training seeds, and report each flying condition. A single 82-flight test carries about ±11 points of noise.
- **Data.** Split real flights by date, region and pilot. Check training rights before using logs, and
  never commit raw tracks or pilot names.

## Current state

**New work uses the `world` pilot and simulator.** It finished 74.0% of the locked 2026 test, against 61.5% for a
tuned conventional pilot. Read the [results](docs/world/README.md) and [model card](models/world/README.md) first.

**The recommended pilot is `models/world/core.pt` with `core-finder.pt`,** a small network that finds the thermal's centre. On sealed 2022 days it beat `wide.pt` by
2.5 points in normal air and 10.8 in very rough air, at 1.3 km/h less speed ([study](docs/world/sensing/README.md)). Compare new pilots against it.
Start training from `wide.pt`, which is `pilot.pt` with a little more training on wider conditions, and turn the finder on (`world_sense_study.py --arms learned`). Keep
`pilot.pt` for the 2026 test. `no-map.pt` is the light version without the lift map: its two-point stress gain comes from very
rough air, and it does worse in large-eddy skies ([study](docs/world/frontier/README.md)).
The no-map checkpoint has a saved mask. Use `--map none --drop map` for its continuations.

- Simulator: `soaring_rl/world/`. 4,096 gliders at once in numba, on real HRRR days. `cockpit.py` defines what the pilot sees.
- Scripts: `experiments/world_*.py`. Train with `world_train.py`, score with `world_tools.py`, draw with `world_media.py`.
- It needs `data/world/hrrr.npz`, which is not in git. The model card says how to rebuild it.
- The simulator changed after the 2026 test: cloud pictures now use the weather and drift at the time of the scan, and the first altitude
  reading carries the altimeter error. Three original pilots moved by -0.9 to +0.4 points, within noise. `world_score.py run` refuses to add flights to the 2026 test
  from a changed simulator.
- `core.pt` uses the `world_sense.py` format: load it with `world_sense.load` and fly it with `world_sense.fly`. `world_tools.py`, `world_train.py` and `world_media.py` can not use it.
- **Tested and closed** (same study, one budget each): memory networks, climbs reported by three other gliders, and bigger speed bonuses gave no clear gain. True lift within 5 km is worth
  15 points and loses half its value in five minutes, so look for fresh, nearby sensing before better satellite maps.
- `world_pilot.py` scores `core.pt` by default and supports `--pilot wide` and `--pilot no-map`. The older `world_tools.py` defaults to `pilot.pt`. The robustness study locks
  `world_tools.py`, `world_train.py`, `world_transfer.py`, `world_holdout.py`, `world_robustness.py` and `soaring_rl/world/` by hash. After editing any of them, its report only rebuilds from commit `14feda6`.
  The frontier report rebuilds from `fc80b8c`. The sensing test locks `soaring_rl/world/`, its `world_sense*.py` scripts and `design.md` at `af45e7a`.
  Commit IDs changed on 17 December 2026. [Look up an old one](docs/history/commit-ids.md), and never push a branch from a clone made before then.
- Editing any file in `soaring_rl/world/` recompiles everything and can change the physics. Never edit while runs are queued.
- The 2026 test days, Kansas, the 2022 days in `data/world/world-2022.npz` and `data/world/sensing-2022.npz`, and the 2021 dates in `data/world/frontier-2021.npz` are used up. Choose on `split="val"` and lock new days before the next claim.
- Compare pilots on the same seeds with `world_tools.paired`. Training seeds differ by about a point, and 1,024-flight checks can
  mislead by 3 points, so use at least 4,096.
- The altered (`shift=1`) simulator is mostly a turbulence test: it multiplies gusts by 2.5, which alone costs 23 points. Check that
  against recordings before training for it, and report results with normal turbulence too (`tune=dict(rough=0.4)`).
- Longer training with the map finished most often in ordinary turbulence but is 1.3 km/h slower. It needs new days before promotion. Check
  paired speed and circling as well as completion.

**The rest of this section describes the older pilots.**

Start with the [README](README.md) for the current aircraft, agents and benchmark. The default
for `eval_model.py` and `eval_suite.py` is `autonomous`, the eight-frame pilot in
`models/autonomous_pilot` with no external guidance. The historical benchmark retains its
four profile names. The assisted `completion` profile uses whole-route glide guidance. The `cruise`
profile uses the clearance-trained checkpoint. Both fly the same corrected lift-limited aircraft.

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run python experiments/eval_model.py --agent autonomous --level test:boss --eval-episodes 3 --out experiments/results/demo
```

- Historical profiles live in `experiments/profiles.py`. Each pairs exact weights with its observation and guidance settings.
- Training runs through `experiments/run.py`, which flies on the CPU and updates on the GPU (`--update-device`). The [experiment guide](experiments/README.md) includes the checkpoint-producing recipes.
- Physics, sensors, weather, routes and cockpit-only guidance live in `soaring_rl/envs/`. Audit and scenario panels live in `experiments/overnight/`.
- Use `experiments/benchmark.py` for same-seed comparisons. Freeze a checkpoint before scoring. Count physical completions and report the 300 m reserve, landouts and timeouts alongside paired cruise performance.
- Keep demonstration, checkpoint selection, confirmation and test seeds separate. The 17 historical sweep buckets use 30 starts each; the expanded release panels are defined in `experiments/overnight/panels.py` and `experiments/benchmark.py`.
- Log commands, seeds and unsuccessful experiments in [EXPERIMENTS.md](experiments/EXPERIMENTS.md). Keep periodic checkpoints and raw working outputs under ignored `experiments/results/`. Use one torch thread per worker.
- README flight animations come from scored trajectories. Keep their case IDs and benchmark manifest with the published scorecard. Earlier simulator scores and media in the experiment log describe their recorded revisions.
- Sparse lift, strong winds and centring narrow thermals remain important failure modes. Improving shaped return alone is insufficient evidence of better flying.

## Original pipeline (kept for reference)

Behavioural cloning on 348 WeGlide flights (LSTM, 12D state), then recurrent PPO with a
13D observation via `scripts/train_e2e.py`, `train_il.py`, `train_rl.py`. Its checkpoints are
in `checkpoints/bc/` and `checkpoints/ppo/best_model.zip`. Known issues: the bank and speed labels are
computed from turn rate and groundspeed, which are also inputs, and the speed label is groundspeed
rather than airspeed. Docs:
`docs/architecture.md`, `docs/training.md`, `docs/training-guide.md`, `docs/data-pipeline.md`.
