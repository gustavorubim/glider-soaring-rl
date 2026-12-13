# Glider Soaring RL

A reinforcement-learning pilot flies a simulated ASK-21 around cross-country courses. It has to find
lift, round every turnpoint in order and reach the finish before time runs out. When it has enough
height to glide home, a route controller can take over and fly directly to the next turnpoint.

## Fly the packaged agent

```bash
uv sync --dev
uv run python experiments/eval_model.py --agent completion --level test:boss \
    --eval-episodes 30 --eval-seed-base 39000 --trajectories --out experiments/results/boss
```

| Profile | Pilot | When to use it |
|---|---|---|
| `completion` (default) | Eight-frame PPO with route glide guidance | Cross-country task completion |
| `cruise` | Four-frame, clearance-trained PPO with lift memory and route guidance | Compare cruise time, circling and ground clearance |
| `unassisted` | Same eight-frame weights, route guidance disabled | Isolate what the controller contributes |
| `baseline` | The capped four-frame parent with route guidance | Measure gains over the earlier policy |

## Flight results

**Comparison with the previous simulator.** PR 18 published **241/360** core finishes for these same
weights and guidance. The current result is **14 fewer**. Replaying PR 18 on this Mac produced
248/360 physically valid finishes, versus 227/360 on the corrected aircraft. Across identical
starts, the release gained 35 finishes and lost 56. The speed and completion benefit from
guidance below is a separate comparison within the current aircraft.
[Same-machine comparison and changed flights](docs/benchmark/latest/README.md#why-the-previous-release-scored-higher)

The default pilot finished **227/360 core tasks (63.1%)**. On **205** of those flights
it stayed at or above 300 m AGL from launch to finish. The other 133 starts ended in
133 landouts and 0 timeouts. In shifted skies it completed
**95/210** tasks, including 88 above the reserve throughout. On its completed core flights,
median cross-country speed was **39.6 km/h**, median elapsed time was 153 minutes and
the median fraction of the flight spent circling was 27%.

| Panel | Completion | Cruise | Baseline | Unassisted |
|---|---:|---:|---:|---:|
| Core | 227/360 | 220/360 | 210/360 | 220/360 |
| Stress | 15/150 | 13/150 | 14/150 | 15/150 |
| Shifted skies | 95/210 | 92/210 | 88/210 | 95/210 |
| Familiar families | 749/1248 | 774/1248 | 726/1248 | 735/1248 |
| Measured wind | 12/57 | 18/57 | 15/57 | 12/57 |

On the 220 core courses both versions finished, route guidance cut elapsed time by
**15.9%** on average and cut circling by **6.6 minutes** per flight.
It gained 7 completions and lost 0 against the same weights flying unassisted.
The clearance-trained pilot finished 774 of 1,248 familiar-family starts and
18 of 57 measured-wind starts. It remains an alternative for those conditions. Strong wind and
sparse lift still cause frequent landouts. [Full scorecard, failure breakdowns and per-flight data](docs/benchmark/latest/README.md)

## Watch the pilots fly

Each animation replays a scored pair. The core example is the shared finish closest to the median
guided/unguided time ratio. The two shifted-sky examples are the lowest seeds where only one of
the two trained pilots finished, one in each direction.

**Whole-route guidance on a typical shared finish**

width_250m, seed 46014. unassisted finished at 192.8 min (minimum 801 m). completion finished at 165.2 min (minimum 750 m).

![Whole-route guidance on a typical shared finish, showing both ground tracks and altitude over time](docs/media/release/core-guidance.gif)

**Shifted sky · eight-frame pilot finishes**

night:ordinary@shifted, seed 4900001. cruise landed out at 26.9 min (minimum 149 m). completion finished at 158.3 min (minimum 301 m).

![Shifted sky · eight-frame pilot finishes, showing both ground tracks and altitude over time](docs/media/release/shifted-completion.gif)

**Shifted sky · clearance-trained pilot finishes**

night:ordinary@shifted, seed 4900009. cruise finished at 123.7 min (minimum 466 m). completion landed out at 61.8 min (minimum 148 m).

![Shifted sky · clearance-trained pilot finishes, showing both ground tracks and altitude over time](docs/media/release/shifted-cruise.gif)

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

## Reproduce and explore

- [Training commands and checkpoints](experiments/README.md) · [Packaged models](models/README.md)
- [Experiment log](experiments/EXPERIMENTS.md) · [Core and stress definitions](docs/task_review.md)
- [Physics and soaring theory](docs/theory.md) · [Environment API](docs/environment.md)
- [WeGlide calibration and data pipeline](docs/data-pipeline.md) · [Documentation index](docs/README.md)
