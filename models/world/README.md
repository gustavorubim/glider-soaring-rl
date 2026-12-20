# World pilot

**December 20, 2026 · Locked default.** The packaged cockpit pilot is Core, training
seed 4. [Core lock](core-lock.json) records the weights and settings. The loader checks
the selected files before loading them. Core needs `core.pt`, `core-finder.pt` and
`lift.pt`. Only the optional Predictive profile also needs `visual-predictor.pt`.
Use `world_pilot.packaged()` with `world_sense.fly` for the corrected finder reset.
Navigation uses GPS for the displayed leg and terrain lookup. Physical position
determines turnpoint credit. [December validation and limits](../../docs/world/december/README.md).

Use **`core.pt`** for new simulator research. It continues a `wide` pilot for 10 million decisions with a second small network,
`core-finder.pt`, that works out where the thermal's centre is. On [sealed 2022 days in six states](../../docs/world/sensing/README.md#the-sealed-test) this seed 4
pilot finished 77.5% of normal tasks and 30.6% of stress tasks. Averaged over five seeds, the recipe finished 2.5 points more normal tasks than `wide` and 10.8 more in 2.5 times turbulence.
It is 1.3 km/h slower in normal air. The finder reads only the glider's own position, variometer and bank.

For the [preferred simulated camera profile](../../docs/world/visual/README.md), run
`python experiments/world_pilot.py --pilot predict`. It adds [visual-predictor.pt](visual-predictor.pt)
to Core. The 23-input network has hidden widths 48 and 32 and predicts mean lift and the chance
of lift above 1 m/s along seven tracks. A fixed rule uses the predictions to adjust cruise heading.
With no detections Core flies unchanged. The published predictor belongs to Core seed 4, which
finished 72.56% of normal and 68.60% of 1.6× tasks on the independent 2020 dates.
The five-seed recipe gained 1.45 points on average against Core on these two panels.
In a [follow-up test on 2019 dates](../../docs/world/routes/README.md), the advantage over
Core fell from +1.57 points to −0.10 when the simulated camera mixed missing, delayed and
misplaced detections with outages. Predictive has no guarantee of detecting unreliable cues.
All scores from this study use the corrected horizontal gust projection. The optical sensor
is synthetic and has no real-flight validation.

For the earlier [fixed camera rule](../../docs/world/thermal/README.md), run
`python experiments/world_pilot.py --pilot camera`. It uses these same two Core networks and a fixed
cruise steering rule. The simulated detector updates every 20 seconds with a 10-second delay and
5 km range. In large-eddy flows it returns no detections. Core remains the default.

**`wide.pt`** is the previous default, and still the starting point for training. It continues the seed 4 pilot for eight PPO updates
under a mixture of ordinary and perturbed flight conditions. In the
[locked 2022 comparison](../../docs/world/robustness/README.md), that checkpoint finished
82.13% of normal tasks and 26.95% of stress tasks. All five continuations improved stress completion.
The stress test uses the same altered settings as the training, so it says little about other kinds of bad weather.
Ground calibration remains an optional simulation setting. All pilots use the shared diversion controller.

Use **`no-map.pt`** when there are no satellite pictures or the second network is too heavy. On the
[locked six-region study](../../docs/world/frontier/README.md) this seed 4 pilot finished 80.81% of
normal tasks and 29.22% of stress tasks. Its recipe's two-point stress gain over `wide.pt` comes from very rough air
and disappears in normal turbulence. In large-eddy skies the recipe finished 1.2 points fewer tasks.
The packaged checkpoint flew 1.17 km/h slower and circled 2.56 minutes longer on shared
normal finishes. It masks all 98 lift-map inputs after normalization, leaving 117 active
values in the original 215-value interface. It skips the lift estimator entirely.

The original `pilot.pt` picks a plan every 10 seconds from 215 values a real cockpit could supply.
On the locked 2026 test it finished 74.0% of tasks, against 61.5% for a tuned conventional pilot.
[Results and limits](../../docs/world/README.md).

This is simulator research. It does not provide real-flight guidance.

| File | What it is |
|---|---|
| `core.pt` | Recommended checkpoint. Same network, inputs and plan cadence as `wide.pt`, trained with the centre finder. [Weight digest](../../docs/world/sensing/freeze.json) under `learned-4` |
| `core-finder.pt` | The centre finder: 289,017 weights. `core.pt` needs it. Estimates lift on 121 circles around the glider every 10 seconds while circling |
| `no-map.pt` | Light version without the lift map. Twenty PPO updates from `wide.pt` with the entire map group disabled. [Locked digest](../../docs/world/frontier/freeze.json) under `blind-4`. The file was [republished](../../docs/world/frontier/published.json) to remove a local folder path, with the same network |
| `wide.pt` | Previous default. Same architecture, observation vector, lift map and plan cadence as the original. [Weight digest](../../docs/world/robustness/freeze.json) under `wide-4` |
| `pilot.pt` | The pilot: 232,590 weights (909 kB) plus the larger critic used only in training |
| `lift.pt` | The lift map: 101,930 weights. It is an input to the pilot, but a pilot trained without it finished just as often |

**It decides:** cruise, circle left, circle right or head for a field, with a heading, speed setting, bank and circle shift.
A simple autopilot flies the plan once a second.

**It sees:** task and time, airspeed, height, a modelled variometer, estimated wind, the glider's polar, its last climbs, a
forecast issued before launch, nearby landing fields and optionally the lift map. [Exact list](../../soaring_rl/world/cockpit.py).

**It costs** 0.2 ms per decision on one desktop CPU thread, and 2 to 9 ms per lift map every four minutes.
`core.pt` adds about 0.9 ms per decision while circling. Not tested on a Raspberry Pi.

## Set up the weather

The simulator needs `data/world/hrrr.npz` (about 300 MB), which is too large for this repository. This rebuilds it from public NOAA
data. It leaves about 19 GB of downloads in `experiments/results/world/hrrr`, which you can delete afterwards.

```bash
uv sync --dev
uv pip install --target experiments/results/flight-archive/deps --no-deps numcodecs==0.16.3 pyproj==3.7.2
uv run python -m soaring_rl.world.hrrr
```

## Fly it

Run these from the repository root with `PYTHONPATH` set to `.;experiments` on Windows or `.:experiments` elsewhere.

```bash
uv run python experiments/world_pilot.py
uv run python experiments/world_pilot.py --pilot wide
uv run python experiments/world_pilot.py --pilot no-map --stress --device cuda
uv run python experiments/world_media.py flight --pilot models/world/wide.pt --device cpu --seed 927000001 --split val --out my-flight
```

The first three commands score 4,096 validation flights each. Use the same stress and
device options for a direct comparison. Only `world_pilot.py` and the `world_sense*` scripts can fly `core.pt`. `world_media.py` can not draw it yet. The last command draws a GIF in `docs/media/world`.
The original study used CUDA and a batch of 1,536. Batch size affects individual replays.
Train with the finder through `world_sense_study.py --arms learned`.
Continue a no-map pilot with `--map none --drop map`. Start map experiments from `wide.pt`
because the trained mask is stored with the actor.

## Train it again

The commands below reproduce the original training recipe. See the
[continuation protocol](../../docs/world/robustness/reproduction.md) for the follow-up study.

```bash
uv run python experiments/world_les.py train 10
uv run python experiments/world_les.py val 4
uv run python experiments/world_lift.py collect
uv run python experiments/world_lift.py train
uv run python experiments/world_train.py --name world --seed 4 --decisions 80e6 --les 0.15
```

Training flies 4,096 gliders at once. The last step took 0.6 to 1.2 hours per seed on an RTX 4070, with other runs sharing it.
A rerun will not match weight for weight. Reward, sky settings and every option are stored inside `pilot.pt`.
The 2026 test days are now used up: choose future pilots on validation days and confirm them on new ones.
