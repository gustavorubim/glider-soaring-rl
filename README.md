# Glider Soaring RL

Two neural pilots fly a simulated ASK-21 through ordered turnpoints. Both control bank
and speed from simulated instruments and imperfect cloud cues. The true lift field
stays hidden. This is simulator research. Neither pilot provides real-flight guidance.

| Pilot | What flies the aircraft | Status |
|---|---|---|
| [`autonomous`](models/autonomous_pilot/) | Eight-frame PPO at 1 Hz | Default and comparison baseline |
| [`cockpit`](models/cockpit_pilot/) | The same PPO plus a balanced-replay SAC adjustment every four seconds | Opt-in research candidate |

[Watch nine baseline flights](#watch-the-pilots-fly) · [Matched flight paths](docs/day-study/flights.png) · [Results](docs/day-study/README.md) · [Training guide](experiments/README.md)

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

## Keep benchmarking

The [forecast-selected benchmark](docs/altair/README.md#which-tasks-belong-in-the-benchmark)
separates the effect of choosing a day from changing task distance.
On 60 offered dates, the original weather screen accepted 41. A stricter
rule accepted 24 and assigned the same 40–80 km task to every pilot.
Cockpit SAC finished 33/48 starts, keeping 300 m on 21. Autonomous
finished 27/48 and kept reserve on 18. Both earned fewer kilometres
per offered date. Keep the [fixed comparison](docs/altair/scorecard.png)
alongside the [forecast results](docs/altair/planning.png). Fading,
legacy and simulator stress tests are scored separately.

The [direct PPO study](docs/altair/README.md) compares reconstructed
netto, cockpit inputs, three network widths and sensitivity to instrument
and weather changes. The 128-unit student finished 49.2% of the fixed
regional tasks but spent 17.8 extra minutes circling on shared finishes
with Autonomous. None of the seven new policies qualified for promotion.
Explore the [flight replay](docs/altair/replay.html),
[ground tracks](docs/altair/flights.png), [robustness chart](docs/altair/robustness.png)
and [offline reproduction guide](experiments/README.md#direct-ppo-and-instrument-robustness).

The [strategic transfer comparison](docs/stride/README.md) tests mixed
training, predictive thermal cues and pilot-specific preflight planning.
Mixed training finished 50.4% of fresh 60 km draws versus 49.2% for
Strategic PPO. The advantage was uncertain. The more conservative planner
increased finishes for all six pilots, with mixed effects on distance.
See the [interactive flight replay](docs/stride/replay.html),
[comparison chart](docs/stride/scorecard.png),
[Autonomous input sensitivity](docs/stride/README.md#is-autonomous-exploiting-a-shortcut) and
[reproduction steps](experiments/README.md#strategic-transfer-and-preflight-risk).

The [Horizon v2 study](docs/venture/README.md) compares strategic PPO,
recurrent checkpoints, a privileged lift diagnostic and satellite-informed
preflight planning. Strategic PPO finished 56.1% of the fixed 60 km tasks
versus 48.8% for Autonomous. Its advantage was uncertain and it lost
ground on legacy tasks. Both packaged pilots remain unchanged.
Explore the [paired replay](docs/venture/replay.html), [scorecard](docs/venture/scorecard.png)
and [offline preflight map](docs/venture/preflight.html).

The [regional preflight study](docs/horizon/README.md) includes an
[offline weather viewer](docs/horizon/preflight.html), [paired tracks](docs/horizon/flights.png)
and a [three-seed recurrent PPO comparison](docs/horizon/scorecard.png).
Quadrupling the training budget reduced completion on new 60 km tasks.
The regional planner increased completed kilometres for autonomous at
the cost of fewer reserve finishes. Both packaged pilots remain unchanged.

The [seasonal Florida benchmark](docs/season/README.md) separates forecast-selected
tasks from challenge, stress and legacy tests. On a fixed 60 km task, autonomous
finished 21 of 35 accepted dates and 2 of 25 declined dates. Cockpit finished
19 and 4, respectively. Asking for 83 km on average on those accepted dates
reduced both completion and credited distance for both pilots. See the
[scorecard](docs/season/scorecard.png), [flight paths](docs/season/flights.png)
and [offline reproduction steps](experiments/README.md#seasonal-forecast-benchmark).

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
