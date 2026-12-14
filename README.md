# Glider Soaring RL

An autonomous PPO pilot flies a simulated ASK-21 across country. It has to find lift, decide
when to leave a thermal and round every turnpoint before the deadline. The network commands
bank and target airspeed every second, including on final glide. It sees simulated instruments,
navigation data and imperfect cloud cues. The simulator keeps the true lift field hidden.

[Watch nine flights](#watch-the-pilots-fly) · [Autonomous flight study](docs/full-pilot/README.md) · [Trained pilot](models/autonomous_pilot/)

[Soaring-day study](docs/day-study/README.md) compares preflight choices, weather models and eight learned controllers. The autonomous release remains the default.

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

## Predictive training study

The [training comparison](docs/predictive/README.md) tests MacCready speed
pretraining and forecasting future climb, energy and reserve. The combined
pilot cut time on shared finishes by 5.6% and lost 7.2 percentage points of
reserve finishes. The autonomous baseline remains the default.

[Compare five pilots locally](docs/predictive/replay.html) ·
[198.6 km task](docs/predictive/shared.gif) ·
[Sparse lift](docs/predictive/shifted.gif)

## Flight computer study

The [cockpit comparison](docs/cockpit-study/README.md) tests MacCready,
thermal centering, a horizontal wind EKF and an eight-scenario speed solver.
The autonomous pilot remains the default. Restoring the simulated cloud image
helped much more than adding speed calculations. [Compare four pilots on the
same two tasks](docs/cockpit-study/replay.html) by opening the HTML locally,
or [watch the shifted-weather flight](docs/cockpit-study/shifted.gif).

The [Florida archive](docs/flight-archive/README.md) and [weather-conditioned
simulator](docs/realism/README.md) measure how far the simulated flights
still differ from contest tracks.

## Counterfactual thermal decisions

In the [counterfactual flight study](docs/fork-flights/README.md), changing a single
thermal decision changed whether the glider finished in 20 of 41 matched encounters.
None of the 12 fine-tuned pilots matched the existing autonomous pilot's 64 finishes
on 120 held-out courses. The packaged pilot remains the default.

[Five futures](docs/fork-flights/fork.gif) · [Shared finish](docs/fork-flights/shared.gif) ·
[Shifted weather](docs/fork-flights/split.gif) · [Scorecard](docs/fork-flights/scores.png)

## Curriculum and rewards

The [curriculum and reward study](docs/reserve-study/README.md) trained 18 continuations.
Combining a weak-turn cost with a height buffer improved completion on the first test,
but the gain did not repeat on 120 fresh courses. The autonomous baseline remains unchanged.

[Scorecard](docs/reserve-study/scores.png) · [Weak lift](docs/reserve-study/weak.gif) ·
[Height buffer](docs/reserve-study/reserve.gif) · [Both rewards](docs/reserve-study/joint.gif)

## Thermal skills study

The autonomous baseline finished **61 of 120** fresh tasks, including 57 with at least
300 m of height throughout. Five continuations trained with three seeds each. None
improved both outcomes on average. The departure pilot averaged 3.3 fewer minutes
circling on shared finishes, but its mean finish count fell to 59.

[Six pilots on the same circuit](docs/thermal-skills/shifted-routes.png) ·
[Synchronized replay](docs/thermal-skills/shifted-comparison.gif) ·
[Seed comparison, methods and decision](docs/thermal-skills/README.md)

## Original autonomous qualification

In the earlier test on a different set of launches, the pilot also finished **61 of 120** courses. It started from the unassisted
eight-frame weights and trained for 1,507,328 additional simulator steps. The basic cockpit
and cloud inputs won validation. Its optional thermal, filtering, energy and performance
calculations are disabled.

| Pilot | Changing weather | Shifted weather | Finished | Stayed ≥300 m throughout and finished |
|---|---:|---:|---:|---:|
| **Autonomous PPO** | **45/60** | **16/60** | **61/120** | **51/120** |
| Parent with the same sensors | 44/60 | 13/60 | 57/120 | 54/120 |
| Original unassisted | 40/60 | 15/60 | 55/120 | 48/120 |
| Completion with route guidance | 40/60 | 15/60 | 55/120 | 48/120 |
| Hybrid + Route | 49/60 | 24/60 | 73/120 | 67/120 |

The new pilot averaged 9.7 minutes faster on the 50 tasks it and its sensor-matched parent
both finished. Its four extra finishes came with three fewer reserve finishes. The 95% paired
interval for the completion difference spans −3.3 to +10.0 percentage points. With one training
seed per recipe, the results support further testing. The autonomous model is the new research baseline. The original benchmark keeps its historical profile names, including `baseline` for the older capped model.

[Selection, matched flights and all 2,338 catalogue starts](docs/full-pilot/README.md)

## Earlier completion benchmark

**Comparison with the previous simulator.** PR 18 published **241/360** core finishes for these same
weights and guidance. The release measured **14 fewer**. Replaying PR 18 on macOS produced
248/360 physically valid finishes, versus 227/360 on the corrected aircraft. Across identical
starts, the release gained 35 finishes and lost 56. The full scorecard also measures the effect of route guidance on this aircraft.
[Same-machine comparison and changed flights](docs/benchmark/latest/README.md#why-the-previous-release-scored-higher)

The assisted pilot finished **227/360 core tasks (63.1%)**. On **205** of those flights
it stayed at or above 300 m AGL from launch to finish. The other 133 starts ended in
133 landouts and 0 timeouts. In shifted skies it completed
**95/210** tasks, including 88 above the reserve throughout. On its completed core flights,
median cross-country speed was **39.6 km/h**, median elapsed time was 153 minutes and
the median fraction of the flight spent circling was 27%.

| Benchmark panel | Tasks finished by the completion pilot |
|---|---:|
| Core | 227/360 |
| Stress | 15/150 |
| Shifted skies | 95/210 |
| Familiar families | 749/1,248 |
| Measured wind | 12/57 |

Strong wind and sparse lift still cause frequent landouts. [Full scorecard, failure breakdowns and per-flight data](docs/benchmark/latest/README.md)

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
