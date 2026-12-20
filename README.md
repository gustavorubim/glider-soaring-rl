# Glider Soaring RL

A learned pilot flies a simulated glider cross-country using only what a real pilot could have: cockpit
instruments and delayed weather data. It is never told where the lift is. This is simulator research and
does not provide real-flight guidance.

**Locked cockpit pilot · December 20, 2026.** [Core and its two estimators](models/world/core-lock.json)
remain the default in [world_pilot.py](experiments/world_pilot.py). The package now separates
GPS navigation from physical scoring and clears the thermal finder's history on launch.
[Decision and validation limits](docs/world/december/README.md) · [Offline weather replay](docs/world/december/forecast-replay.html)

![Learned pilot on a normal cumulus day](docs/media/world/cumulus.gif)

On a locked test of 4,096 tasks over 75 days in 2026, it finished **74.0%**, against **61.5%** for a tuned conventional
pilot with the same inputs. It was ahead in all seven flying conditions and 15% faster on tasks both finished. It
missed our targets of 80% finished and 75% never below 300 m, and it does badly in an
altered simulator with much rougher air and weaker, narrower thermals. [Results, more flights and limits](docs/world/README.md).

**Use for new experiments** · [core.pt](models/world/core.pt), which adds a small network that
[finds the centre of the thermal](docs/world/sensing/README.md) from the glider's own instruments. On sealed 2022 days in six new states its recipe finished
77.5% of normal tasks, against 75.0% for the previous default, [wide.pt](models/world/wide.pt), and 58.4% for the conventional pilot. In 2.5 times the turbulence it
finished 60.0%, against 49.3% and 39.1%. It flies 1.3 km/h slower than `wide.pt` in normal air.

![Tasks finished on the sealed 2022 days](docs/world/sensing/sealed.png)

**With a simulated cloud camera** · Use `--pilot predict` to compare seven possible tracks using estimated lift at arrival.
On independent 2020 dates, this [lift forecast](docs/world/visual/README.md) improved completion by 1.45 percentage points
over Core and 0.68 over the [fixed camera rule](docs/world/thermal/README.md), averaging normal and moderately rough air.
All three used the corrected variometer. Core remains the default. [Watch two paired flights](docs/world/visual/README.md#what-changed-in-flight).

In the [camera reliability and route ranking study](docs/world/routes/README.md), Predictive gained
1.57 points over Core with the standard simulated camera on 2019 days. Mixed errors erased that gain.
Learning to rank routes with PPO was inconclusive against Predictive. [Compare the tracks](docs/world/routes/demo/paths.png).

The [follow-up study](docs/world/trust/README.md) tested declining uncertain detours, checking lift
predictions in flight and planning for weak lift. None clearly improved on Predictive across five
training seeds. [Compare all five flight paths](docs/world/trust/demo/paths.png).

[no-map.pt](models/world/no-map.pt) is a lighter version
that needs no satellite pictures. It finishes about as many normal tasks as `wide.pt` and does better in very rough air, but worse in
detailed flow simulations. [Study, limits and side-by-side replays](docs/world/frontier/README.md).

The 2026 results and flights here refer to the original pilot and simulator.

![Tasks finished on the locked 2026 test](docs/world/benchmark.png)

| Pilot | What it sees | Status |
|---|---|---|
| [`world`](models/world/) | Instruments, own climbs and forecast, with an optional lift map from delayed imagery. One plan every 10 seconds | **`core.pt` for new work** · `wide.pt` as the training start · `no-map.pt` without imagery · `pilot.pt` for the original comparison |
| [`autonomous`](models/autonomous_pilot/) | Simulated instruments plus a 7 × 7 cloud map drawn from the true lift, at 1 Hz | Default of the older evaluators |
| [`cockpit`](models/cockpit_pilot/) | The same, plus a SAC adjustment every four seconds | Older cockpit experiments |

[Fly or train the world pilot](models/world/README.md) · [Roadmap](docs/roadmap.md) · [Atmosphere model](docs/world/README.md#the-atmosphere-model) · [Older baseline flights](#watch-the-pilots-fly)

**Everything below describes the two older pilots and their simulators.** Their scores can't be compared with the ones above.

## Run both pilots

```bash
uv sync --dev
uv run python experiments/pilots.py compare --panel demo --out first-flights
```

The comparison writes per-flight outcomes, paired scores and a checkpoint lock under
`experiments/results/pilots/first-flights/`. Each output needs a fresh name.
To fly one pilot on the existing synthetic benchmark, use `eval_model.py` or
`eval_suite.py` with `--agent autonomous` or `--agent cockpit`. Omitting the flag selects
`autonomous`. The older `baseline` profile is a different, assisted checkpoint.

## Retained checkpoints

Both packaged pilots are trained and ready to run. The [research archive](models/research/)
also contains the six exact Strategic and Mixed PPO managers used for comparison.
Verify all eight checkpoints and replay one matched scenario without retraining.

```bash
uv run python experiments/verify_checkpoints.py
```

## Keep benchmarking

The [regional benchmark](docs/altair/README.md) compares the same pilots on
two weather screens. The fixed course uses 41 of 60 offered dates. The stricter
screen uses 24 dates and declares 40–80 km tasks before launch. Reserve counts
require staying at or above 300 m throughout the flight.

| Pilot | Fixed 60 km | Forecast-sized | Forecast-sized with reserve |
|---|---:|---:|---:|
| Autonomous PPO | 36/82 | 27/48 | 18/48 |
| Cockpit SAC | 40/82 | **33/48** | 21/48 |
| Strategic PPO | 121/246 | 96/144 | 60/144 |
| Mixed PPO | **124/246** | 97/144 | **64/144** |

Cockpit SAC had the highest forecast-sized completion here and Mixed PPO led on
the fixed course. The two manager rows pool three training seeds on the same
weather draws. Neither manager met the promotion criteria.

**No pilot is clearly best.** The [pilot selection study](docs/relay/README.md) flew
the same 24 dates and distances with fresh simulator draws. Cockpit SAC's lead
did not repeat.

| Pilot | Repeat finishes | Repeat with reserve | Both draws, finishes | Both draws, reserve |
|---|---:|---:|---:|---:|
| Autonomous PPO | 32/48 | 25/48 | 59/96 (61%) | 43/96 (45%) |
| Cockpit SAC | 31/48 | 24/48 | 64/96 (67%) | 45/96 (47%) |
| Strategic PPO | 87/144 | 62/144 | 183/288 (64%) | 122/288 (42%) |
| Mixed PPO | 95/144 | 68/144 | 192/288 (67%) | 132/288 (46%) |

Choosing a pilot before launch or switching in flight finished 61–62% of the repeat
tasks, below the study's 80% target, so the packaged pilots are unchanged.

The stricter screen raised completion rates but reduced completed kilometres
per offered date for every pilot. Legacy and stress tests are scored separately.

[Forecast comparison](docs/altair/planning.png) · [Ground tracks](docs/altair/flights.png) · [Interactive replay](docs/altair/replay.html) · [Earlier studies](docs/history/pilot-studies.md)

### Compare training algorithms

```bash
uv run python experiments/pilots.py train --run trial --strategy residual --algorithms ppo sac sac-balanced recurrent-ppo td3 --seeds 1 2 3
uv run python experiments/pilots.py compare --runs trial --panel validation --out trial-validation
```

Use `residual` to learn adjustments to frozen PPO. Choose `autonomous` or `cockpit`
to train a new controller from scratch with the corresponding observation set.
The packaged cockpit pilot was trained with `residual` and `sac-balanced`.
The same command can score multiple training runs on identical starts.

## What we retained

Balanced replay improved completion on the [original-family transfer check](docs/day-study/paired.csv)
from 25/48 to 31/48. All three seeds lost on the shallow validation day.
Keep it available for comparison while autonomous PPO remains the reference.
The cockpit pilot receives MacCready and glide calculations, thermal estimates, wind
estimates, sensor health, cloud cues and route and forecast context. The synthetic
benchmark supplies development-average weather where forecasts are unavailable.

We retained [weather calibration](docs/realism/README.md), [flight-data replay](docs/flight-archive/README.md)
and [instrument experiments](docs/cockpit-study/README.md) as research tools. The
privileged pilot, preflight selector, separate wind EKF and stochastic solver stay
outside the packaged policies. See the [study archive](docs/history/pilot-studies.md)
for earlier policies, rewards, controllers, results and animations.

## Pipeline overview

```mermaid
flowchart TD
    WG["WeGlide flight tracks"] --> DL["data.py downloads GPS fixes<br/>and detects circling climbs"]
    DL --> DB[("fl_weglide.sqlite")]
    DB -->|"thermal sizes and climb rates"| SIM["SoaringEnv<br/>ASK-21, thermals, wind and cross-country tasks"]
    ALLEN["Allen updraft model"] -->|"thermal radius and density"| SIM
    SIM --> DEMO["Scripted pilot demonstrations"]
    DEMO --> BC["Supervised warm start<br/>imitate bank and speed commands"]
    BC --> PPO["PPO curriculum in SoaringEnv"]
    PPO --> MODELS["Release pilots with route guidance"]
    SIM --> SENSE["Simulated cockpit and optional flight calculations"]
    SENSE --> TRAIN["Autonomous PPO training"]
    PPO -->|"initial weights for three runs"| TRAIN
    TRAIN -->|"validation"| AUTO["Frozen autonomous pilot"]
    AUTO --> EVAL
    AUTO --> COCKPIT["Cockpit candidate · balanced SAC adjustments"]
    SENSE --> COCKPIT
    COCKPIT --> EVAL
    MODELS --> EVAL["Paired benchmark, scorecard and flight GIFs"]
    DB -->|"human flight sequences"| LSTM["Original baseline<br/>LSTM behavioural cloning, then recurrent PPO"]
    DB -->|"detected thermal locations"| TP["Optional thermal prediction<br/>ERA5 weather and U-Net"]
```

To rebuild the flight database from the Florida airports used in the study:

```bash
uv run python data.py download --airports seminole zephyrhills
```

The downloader stores the flight fixes and fits circles to sustained climbing turns. Those measurements
informed the simulator's thermal sizes and strengths. The packaged pilots fly from their saved
weights and simulator configuration. [Data collection and schema](docs/data-pipeline.md) ·
[How the final policy is built](#how-the-final-policy-is-built)

## Fly the autonomous pilot

```bash
uv sync --dev
uv run python experiments/eval_model.py --level night:ordinary --eval-episodes 1 --out experiments/results/demo
uv run python experiments/full_pilot_bench.py fly --level night:ordinary --sky changing --seed 139110000
```

The default for `eval_model.py` and `eval_suite.py` is now `autonomous`. The first flight
command writes a CSV and summary. The second prints an independently audited example.
See the [training study](docs/full-pilot/README.md) and [thermal skills comparison](docs/thermal-skills/README.md).
For the assisted pilot, select `completion` explicitly.

```bash
uv run python experiments/eval_model.py --agent completion --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out experiments/results/boss
```

The assisted `completion` profile loads the eight-frame PPO checkpoint and whole-route glide guidance. [Checkpoint and configuration](models/cloud_map_agent_fs8/)

<a id="watch-the-pilots-fly"></a>
<a id="watch-the-completion-pilot-fly"></a>

## Watch the autonomous pilot fly

The teal track follows the glider around the dashed course. The right map follows the aircraft
across a 1.6 km window. Both maps face north. Green discs show simulated thermals for the viewer
only. The gold ring marks the finish cylinder. The replay slows during a 48-second circling climb.
Watch the altitude trace to see when the pilot trades height for distance.

Each condition has 30 separate gallery starts. The replay shows the finish nearest the median
successful time, or the median attempt if none finished. The counts below include all attempts.
They come from a different draw than the benchmark.

### Thermal density

**Sparse sky · 0.5 thermals/km² · 1/30 finished**

Finished in 51.2 minutes over 50.3 km, with 10.7 minutes circling. Seed 136110025.

![Sparse sky · 0.5 thermals/km² flight with course track, close-up of the glider and altitude history](docs/media/autonomous/density-05.gif)

**Moderate density · 1 thermal/km² · 4/30 finished**

Finished in 102.8 minutes over 92.9 km, with 24.1 minutes circling. Seed 136120004.

![Moderate density · 1 thermal/km² flight with course track, close-up of the glider and altitude history](docs/media/autonomous/density-1.gif)

**Dense sky · 2 thermals/km² · 17/30 finished**

Finished in 132.7 minutes over 112.5 km, with 39.2 minutes circling. Seed 136130017.

![Dense sky · 2 thermals/km² flight with course track, close-up of the glider and altitude history](docs/media/autonomous/density-2.gif)

### Wind, weather and longer tasks

<details>
<summary>Realistic sky · 18/30 finished</summary>

Finished in 117.7 minutes over 84.2 km, with 35.1 minutes circling. Seed 136140011.

![Realistic sky flight with course track, close-up of the glider and altitude history](docs/media/autonomous/realistic-sky.gif)

</details>

<details>
<summary>Long circuit · 12/30 finished</summary>

Finished in 266.2 minutes over 211.5 km, with 95.0 minutes circling. Seed 136150021.

![Long circuit flight with course track, close-up of the glider and altitude history](docs/media/autonomous/long-course.gif)

</details>

<details>
<summary>4 m/s surface wind · 5/30 finished</summary>

Finished in 122.3 minutes over 79.7 km, with 41.2 minutes circling. Seed 136160010.

![4 m/s surface wind flight with course track, close-up of the glider and altitude history](docs/media/autonomous/wind.gif)

</details>

<details>
<summary>Multi-turnpoint course · 15/30 finished</summary>

Finished in 135.6 minutes over 120.0 km, with 32.3 minutes circling. Seed 136170027.

![Multi-turnpoint course flight with course track, close-up of the glider and altitude history](docs/media/autonomous/turnpoints.gif)

</details>

<details>
<summary>Thermal streets · 21/30 finished</summary>

Finished in 110.7 minutes over 93.8 km, with 43.0 minutes circling. Seed 136180003.

![Thermal streets flight with course track, close-up of the glider and altitude history](docs/media/autonomous/thermal-streets.gif)

</details>

<details>
<summary>Measured Tampa winds · 9/30 finished</summary>

Finished in 121.8 minutes over 84.3 km, with 35.1 minutes circling. Seed 136190017.

![Measured Tampa winds flight with course track, close-up of the glider and altitude history](docs/media/autonomous/measured-wind.gif)

</details>

[Flight records and GIF hashes](docs/media/autonomous/cases.json) · [All 270 gallery starts](docs/full-pilot/gallery.csv) · [Benchmark by condition](docs/full-pilot/conditions.csv)

## Technical setup

**Aircraft and controls.** The one-second simulator uses a point-mass ASK-21, a drag polar and a
coordinated turn limited by the lift the wing can produce. The pilot commands bank up to 60° and
target airspeed. Wind changes the ground track. The policy reads air-relative speed.
The nominal best-glide target is 24 m/s. The historical core aircraft changes speed without an explicit kinetic-energy debit. Changing-sky trials also exchange speed and height, and a separate paired test isolates that difference.
The standard aircraft starts at 1,000 m over flat ground and lands out below 150 m.
The score also tracks whether the aircraft stayed at or above 300 m for the whole flight.

**What the pilot sees.** PPO sees the course, cockpit instruments, a lagged noisy variometer, an
estimated wind along and across the course, and a coarse 7 × 7 grid of cloud cues. Clouds can be
displaced, absent above real lift, or present in sinking air. The autonomous pilot stacks eight frames.
In the assisted release profiles, route guidance uses the polar, estimated wind and remaining legs to pick an affordable speed between
24 and 34 m/s. It keeps a height allowance for turns, sink and wind error. PPO retains control when
the estimated height budget cannot cover the route.

**Training reward.** The eight-frame policy learned with a capped glide-surplus potential. Its
potential in kilometres is `min(0, (34 × height above the floor − wind-adjusted metres to go) / 1000)`.
Training pays ten times the change in potential and charges 0.01 per second. Each intermediate
turnpoint pays 10, a finish pays 300 and a landout costs 100. Height above final-glide requirements
adds no potential. The clearance-trained pilot instead earns a terminal mission payoff for finishing
with time and height in reserve, with a penalty for time below 300 m. Its undiscounted shaping sums
to the same terminal payoff up to a start-state constant. The release simulator treats deadline
expiry as a terminal failure.

## How the final policy is built

The [autonomous study](docs/full-pilot/protocol.md) trains four policies for 1,507,328 steps
each at eight frames of 88 inputs. One starts from random weights. Three continue from the
eight-frame checkpoint below, with different sets of additional flight calculations enabled.
All four control the entire flight. Validation uses only the final update of each run.

### Release checkpoint lineage

The supervised stage uses behavioural cloning. A scripted pilot flew 200 simulated demonstrations
on seeds 0–199 and finished 140. The actor learned its bank and speed commands by minimizing
mean squared error. The critic learned to predict discounted returns. PPO then continued training
from that checkpoint, first on triangles and later on randomized courses and realistic skies.
[Demonstration collection and supervised training](experiments/pretrain_demos.py)

```mermaid
flowchart TD
    WG["WeGlide flights"] -->|"thermal sizes and strengths"| SIM["SoaringEnv simulator"]
    SIM --> PILOT["Scripted thermalling pilot<br/>200 demo flights, 140 finish"]
    PILOT --> IL["Supervised warm start<br/>actor learns pilot actions<br/>critic learns discounted returns"]
    IL --> C5["PPO on the 3 x 15 km triangle<br/>exact lift at the glider"]
    C5 --> X1["PPO fine-tune on the 3 x 50 km triangle"]
    X1 --> G4["PPO on random tasks, 30 to 200 km<br/>height valued at L/D 34, exact wind added to observations"]
    G4 --> R3["PPO on a realistic-sky curriculum<br/>cloud map added (zero-initialised inputs), vario, wind estimate<br/>thermals 450 m down to 150 m, busy to sparse, drifting with the wind"]
    R3 --> F1["PPO fine-tune on the same curriculum<br/>selected at 250k steps on 50 realistic-sky validation tasks"]
    F1 --> P3["Phase 3 checkpoint<br/>cloud_map_agent"]
    P3 --> CF["Wind read in the course frame<br/>same weights (cloud_map_agent_course)"]
    CF --> CAP["PPO fine-tune on harder skies, potential capped at final glide<br/>checkpoint picked on 160 hard and easy validation tasks"]
    CAP --> CAPM["Capped four-frame parent<br/>cloud_map_agent_cap"]
    CAPM --> FS8["8 stacked frames instead of 4 (older frames start at zero weight), PPO fine-tune<br/>checkpoint picked on 160 validation tasks, confirmed on 480 fresh ones"]
    FS8 --> FINAL["completion<br/>cloud_map_agent_fs8 with route guidance"]
    CAPM --> MEM["PPO with four frames and memory of observed lift<br/>changing skies, 500k steps"]
    MEM --> CLEAR["PPO with a terminal clearance objective<br/>mixed skies and route guidance, 500k steps"]
    CLEAR --> CRUISE["cruise<br/>overnight_general_candidate with route guidance"]

    classDef data fill:#eef2f7,stroke:#7a8ca3,color:#1f2d3d
    classDef il fill:#fff2d6,stroke:#c9962b,color:#3d2c00
    classDef rl fill:#dff3e4,stroke:#3c8d57,color:#0f3a1e
    classDef result fill:#e3ecfb,stroke:#3b6fc4,color:#0d2a5c
    class WG,SIM,PILOT data
    class IL il
    class C5,X1,G4,R3,F1,CAP,FS8,MEM,CLEAR rl
    class P3,CF,CAPM,FINAL,CRUISE result
```

The two release profiles share the capped four-frame parent. For `completion`, the older four
frames started with zero input weights, preserving the parent policy at the start of the eight-frame
fine-tune. The selected checkpoint was saved at 1M steps. The `cruise` branch kept four frames,
added memory of encountered lift, and trained for completion, time and clearance. The release
benchmark evaluates the frozen checkpoints with route guidance. [PPO training commands](experiments/README.md) ·
[Clearance checkpoint lineage](models/overnight_general_candidate/reproduce-selected.md)

Retraining from scratch does not reliably reproduce these agents: the chain is very sensitive to
the seed and the runtime, and clean reruns of it scored far below the shipped checkpoints. Treat the
committed checkpoints under `models/` as the reference and fine-tune from them
([details](experiments/README.md#earlier-r3-f1-and-capped-stages)).

### Original human-flight imitation pipeline

The original baseline learns from the recorded WeGlide flights. It trains an LSTM on flight
sequences, using derived bank and pitch labels, then warm-starts recurrent PPO in the simulator.
With the flight database built, the end-to-end entry point runs both stages:

```bash
uv run python scripts/train_e2e.py
```

The individual stages are also available in `scripts/train_il.py` and `scripts/train_rl.py`.
[Original architecture](docs/architecture.md) · [Training walkthrough](docs/training-guide.md)

## Benchmark

The following command compares the historical release profiles. For the autonomous pilot, see the [matched tests and catalogue sweep](docs/full-pilot/README.md).

```bash
uv run python experiments/benchmark.py --jobs 8 --out experiments/results/release
```

Four frozen profiles fly identical starts. The scorekeeper checks physical waypoint crossings,
elapsed time, landouts, timeouts and true minimum altitude. It sets the reward returned to each
benchmark policy to zero. Speed and circling comparisons use the same tasks completed by both
pilots. All-start completion and reserve counts include the failures.

| Panel | Starts per profile | What changes |
|---|---:|---|
| Core and stress | 360 + 150 | Thermal density and radius, wind strength and task length, including 300 km tasks |
| Shifted skies | 210 | Seven course families with changing lift, wind and instrument conditions |
| Familiar families | 1,248 | Six previously studied families across 52 seed blocks |
| Thermal streets and drag polar | 120 + 60 | Matched draws with organized lift or altered aircraft drag |
| Sounding and wind control | 57 + 57 | Measured Tampa wind profiles and synthetic winds on the same courses |
| Aircraft response | 32 + 32 | Reference speed response and speed–height energy exchange |
| No lift | 12 | Negative control for false finishes |

These are simulation trials. The sounding panel uses real wind profiles with generated thermals and
courses. Fixed benchmark seeds have been used in earlier comparisons, so these are repeatability
and transfer checks. New checkpoints should be selected on separate validation seeds.

## Components

| Part | Where | What it does |
|------|-------|--------------|
| Data pipeline | `data.py` | Downloads WeGlide flights, detects thermals, stores them in SQLite |
| Simulator | `soaring_rl/envs/` | Gymnasium env: ASK-21 dynamics, thermal field, wind, tasks, sensors, cloud cues |
| Experiments | `experiments/` | PPO training, paired benchmarks, plots and scored flight replays |
| Trained models | `models/` | Packaged checkpoints, configurations and training lineage |
| Imitation learning | `soaring_rl/imitation/`, `scripts/train_il.py` | LSTM behavioral cloning from real flights |
| Original RL | `soaring_rl/rl/`, `scripts/train_rl.py` | Recurrent PPO with BC warm start and curriculum |
| Evaluation | `soaring_rl/evaluation/`, `scripts/diagnostics.py` | Training plots, flight summaries, videos |
| Flight viewer | `viz/` | Browser viewer for flights and detected thermals |
| Thermal prediction | `thermal_prediction/` | Predicts thermal maps from ERA5 weather (separate, optional) |

## Reproduce and explore

- [Training commands and checkpoints](experiments/README.md) · [Packaged models](models/README.md)
- [Experiment log](experiments/EXPERIMENTS.md) · [Core and stress definitions](docs/task_review.md)
- [Physics and soaring theory](docs/theory.md) · [Environment API](docs/environment.md)
- [WeGlide calibration and data pipeline](docs/data-pipeline.md) · [Documentation index](docs/README.md)
