# Glider Soaring RL

A reinforcement-learning pilot flies a simulated ASK-21 around cross-country courses. It has to find
lift, round every turnpoint in order and reach the finish before time runs out. When it has enough
height to glide home, a route controller can take over and fly directly to the next turnpoint.

[Watch the completion pilot fly in different thermal densities](#watch-the-completion-pilot-fly).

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
    PPO --> MODELS["Packaged pilots and route guidance"]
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

## Fly the packaged agent

```bash
uv sync --dev
uv run python experiments/eval_model.py --agent completion --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out experiments/results/boss
```

The default `completion` profile loads the eight-frame PPO checkpoint and whole-route glide guidance. [Checkpoint and configuration](models/cloud_map_agent_fs8/)

## Flight results

**Comparison with the previous simulator.** PR 18 published **241/360** core finishes for these same
weights and guidance. The current result is **14 fewer**. Replaying PR 18 on this Mac produced
248/360 physically valid finishes, versus 227/360 on the corrected aircraft. Across identical
starts, the release gained 35 finishes and lost 56. The full scorecard also measures the effect of route guidance on this aircraft.
[Same-machine comparison and changed flights](docs/benchmark/latest/README.md#why-the-previous-release-scored-higher)

The default pilot finished **227/360 core tasks (63.1%)**. On **205** of those flights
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

## Watch the completion pilot fly

All flights use the same eight-frame `completion` pilot with route guidance. The box on the course map
shows the area enlarged at right. Each local map covers **6 × 6 km** at the same scale. Green discs
show simulated thermal columns drifting with the wind. Disc size shows radius and darker green
indicates a stronger column. Open circles are the imperfect cloud cues used to build the pilot’s
coarse cloud map. The pilot senses lift through its variometer. The teal line in the local view traces
its last three minutes, so you can see when it circles and when it leaves on a glide.

### Thermal density sweep

The pilot finished **1/30** courses at 0.5 thermals/km², **10/30** at 1 thermal/km², and **23/30**
at 2 thermals/km². Each GIF shows the successful flight closest to the median finish time in its
density bucket. The buckets use the same task distribution and different course and weather seeds.

**Sparse sky · 0.5 thermals/km²**

59 km in 68.0 minutes, including 13.8 minutes circling. Seed 42018 was the only finish in this bucket.

![A sparse sky with moving thermal columns and the pilot completing a 59 km course](docs/media/completion/density-05.gif)

**Moderate density · 1 thermal/km²**

102 km in 154.2 minutes, including 65.7 minutes circling. Seed 41016.

![The completion pilot finding lift and finishing a 102 km course at one thermal per square kilometre](docs/media/completion/density-1.gif)

**Dense sky · 2 thermals/km²**

87 km in 133.2 minutes, including 22.7 minutes circling. Seed 40008.

![The local sky and completed 87 km track at two thermals per square kilometre](docs/media/completion/density-2.gif)

### Other completed tasks

**Long out-and-return** · 194 km in 351.4 minutes, seed 54011.

![The pilot following moving thermals on a 194 km out-and-return](docs/media/completion/long-course.gif)

**Thermal streets** · 88 km in 119.8 minutes, seed 5500002.

![The glider finishing an 88 km course in organized bands of lift](docs/media/completion/thermal-streets.gif)

**Measured Tampa winds** · 50 km in 57.8 minutes, seed 7500006.

![Drifting simulated thermals and a completed 50 km flight in measured Tampa winds](docs/media/completion/measured-wind.gif)

<details>
<summary>Three more finishes in a realistic sky, surface wind and a multi-turnpoint course</summary>

**Realistic sky** · 109 km in 155.4 minutes, seed 39003.

![The pilot completing a 109 km course in a realistic sky](docs/media/completion/realistic-sky.gif)

**4 m/s surface wind** · 84 km in 140.8 minutes, seed 50002.

![The pilot completing an 84 km course in 4 m/s surface wind](docs/media/completion/wind.gif)

**Multi-turnpoint course** · 96 km in 107.3 minutes, seed 4904008.

![The pilot following all turnpoints and finishing a 96 km course](docs/media/completion/turnpoints.gif)

</details>

[Flight records for every GIF](docs/media/completion/cases.json) · [Results for all benchmark conditions](docs/benchmark/latest/conditions.csv)

## Technical setup

**Aircraft and controls.** The one-second simulator uses a point-mass ASK-21, a drag polar and a
coordinated turn limited by the lift the wing can produce. The pilot commands bank up to 60° and
target airspeed. Wind changes the ground track. The policy reads air-relative speed.
The nominal best-glide target is 24 m/s. The historical core aircraft changes speed without an explicit kinetic-energy debit. Changing-sky trials also exchange speed and height, and a separate paired test isolates that difference.
The standard aircraft starts at 1,000 m over flat ground and lands out below 150 m.
The score also tracks whether the aircraft stayed at or above 300 m for the whole flight.

**What the pilot sees.** PPO sees the course, cockpit instruments, a lagged noisy variometer, an
estimated wind along and across the course, and a coarse 7 × 7 grid of cloud cues. Clouds can be
displaced, absent above real lift, or present in sinking air. The default pilot stacks eight frames.
Route guidance uses the polar, estimated wind and remaining legs to pick an affordable speed between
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
