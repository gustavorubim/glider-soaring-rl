# Release flight benchmark

The four packaged profiles flew **9,352 simulated flights** on macOS arm64 with one CPU thread
per worker. Each profile launched on the same 2,338 scenarios, including paired control variants.
The checkpoint weights and guidance settings were fixed before this rerun.
[Scored simulator revision](https://github.com/gustavorubim/glider-soaring-rl/commit/9ee85f6c874a35d688707877a151b8360408ea67) · [Input hashes and numerical runtime](manifest.json)

## Why the previous release scored higher

PR 18 published **241/360 core** and **20/150 stress** finishes for these exact eight-frame weights with
route guidance. The current release scores **227/360** and **15/150**. To check how much of that gap
survives a change of machine, we reran all 510 starts on the PR 18 checkout using the current release's
Mac, numerical dependencies and policy archive. Every course and weather fingerprint matched. The
old simulator's native finish count and its physically valid finish count are shown separately.
[Published PR 18 results](https://github.com/gustavorubim/glider-soaring-rl/pull/18)

| Panel | Published PR 18 | PR 18 on Mac, native | PR 18 on Mac, by deadline and above floor | Release on same Mac | Newly finished / lost | Reserve finishes, old → new |
|---|---:|---:|---:|---:|---:|---:|
| core (360) | 241 | 248 | 248 | 227 | 35 / 56 | 226 → 205 |
| stress (150) | 20 | 15 | 14 | 15 | 9 / 8 | 8 → 11 |

The same-machine change is -5.8 percentage points in core completion
(two-sided paired sign test p = 0.035). On the same Mac the original aircraft had 106 core landouts and 6 timeouts.
The release had 133 and 0. On the 192 core tasks both aircraft
finished, mean paired elapsed time changed by -0.4%.

Both use the same learned pilot and route logic. The release limits achieved turn curvature to
available lift, supplies air-relative speed to the pilot, initializes velocity consistently with wind,
and enforces the floor and deadline at the scoring transition. These changes were tested together.
This experiment measures their combined effect and cannot assign individual losses to one change.

| Condition | Published PR 18 | Old aircraft on Mac, physical finishes | Release on Mac | Newly finished / lost |
|---|---:|---:|---:|---:|
| boss | 20 | 20 | 14 | 3 / 9 |
| dens_2 | 21 | 23 | 23 | 5 / 5 |
| dens_1 | 8 | 11 | 10 | 5 / 6 |
| dens_0.5 | 2 | 4 | 1 | 0 / 3 |
| width_250m | 30 | 30 | 29 | 0 / 1 |
| width_450m | 30 | 30 | 30 | 0 / 0 |
| wind_0 | 29 | 28 | 27 | 1 / 2 |
| wind_2 | 24 | 23 | 23 | 7 / 7 |
| wind_4 | 5 | 7 | 6 | 4 / 5 |
| km_50 | 26 | 27 | 24 | 3 / 6 |
| km_100 | 24 | 25 | 21 | 3 / 7 |
| km_200 | 22 | 20 | 19 | 4 / 5 |
| dens_0.25 | 1 | 1 | 1 | 0 / 0 |
| dens_0.12 | 0 | 0 | 0 | 0 / 0 |
| width_100m | 4 | 5 | 7 | 4 / 2 |
| wind_6 | 0 | 0 | 0 | 0 / 0 |
| km_300 | 15 | 8 | 7 | 5 / 6 |

The [510 paired previous-aircraft records](previous-aircraft.csv) identify each changed task.
To reproduce the old side, use the scored environment and an independent clean checkout:

```bash
git clone . experiments/results/pr18-replay
git -C experiments/results/pr18-replay checkout --detach e21ef35b4d95e1c6990a2289270b2e1506bc69f5
.venv-score/bin/python docs/benchmark/replay_previous.py --checkout experiments/results/pr18-replay --out experiments/results/pr18.csv
```

## Task completion and reserve

![Finishes for the two promoted profiles and the capped parent in every core and stress condition](conditions.png)

Each cell gives finishes / starts. Parentheses count finishes that stayed at or above 300 m AGL
throughout the flight. The standard landout floor is 150 m.

| Panel | Completion | Cruise | Baseline | Unassisted |
|---|---:|---:|---:|---:|
| Core | 227/360 (205) | 220/360 (198) | 210/360 (189) | 220/360 (198) |
| Stress | 15/150 (11) | 13/150 (12) | 14/150 (10) | 15/150 (11) |
| Shifted skies | 95/210 (88) | 92/210 (82) | 88/210 (75) | 95/210 (88) |
| Familiar families | 749/1248 (674) | 774/1248 (670) | 726/1248 (651) | 735/1248 (661) |
| Measured wind | 12/57 (10) | 18/57 (16) | 15/57 (13) | 12/57 (10) |
| Same courses, log wind | 23/57 (21) | 19/57 (17) | 23/57 (20) | 23/57 (21) |
| Thermal streets | 21/60 (18) | 22/60 (17) | 20/60 (17) | 21/60 (18) |
| Matched shifted field | 26/60 (22) | 26/60 (21) | 24/60 (20) | 26/60 (22) |
| Altered drag polar | 13/30 (11) | 16/30 (14) | 8/30 (6) | 13/30 (11) |
| Matched reference polar | 12/30 (11) | 13/30 (13) | 10/30 (9) | 12/30 (11) |
| Reference aircraft response | 20/32 (18) | 21/32 (21) | 20/32 (19) | 19/32 (17) |
| Coupled speed and height | 21/32 (20) | 15/32 (13) | 16/32 (16) | 17/32 (16) |
| No lift | 0/12 (0) | 0/12 (0) | 0/12 (0) | 0/12 (0) |

## Core flight behaviour

| Profile | Finishes | Landouts | Timeouts | Reserve finishes | Mean seconds below 300 m, all starts | Median course speed, finishes | Median time circling, finishes |
|---|---:|---:|---:|---:|---:|---:|---:|
| completion | 227 | 133 | 0 | 205 | 111 s | 39.6 km/h | 26.8% |
| cruise | 220 | 138 | 2 | 198 | 126 s | 42.1 km/h | 21.2% |
| baseline | 210 | 148 | 2 | 189 | 121 s | 40.4 km/h | 25.2% |
| unassisted | 220 | 133 | 7 | 198 | 111 s | 33.3 km/h | 26.4% |

## Flight time and circling

On the 220 core courses both versions finished, route guidance cut elapsed time by
**15.9%** on average and cut circling by **6.6 minutes** per flight.
It gained 7 completions and lost 0 against the same weights flying unassisted. The table compares identical courses that both pilots finished.
Elapsed change is the mean within-course percentage change. Circling and minimum-altitude changes
are mean paired differences. Gains and losses include all starts. Positive values in the minimum
altitude column mean the first pilot kept more clearance.

| Panel | Comparison | Gains / losses | Shared finishes | Elapsed change | Circling change | Minimum altitude change | Paired completion p |
|---|---|---:|---:|---:|---:|---:|---:|
| core | completion vs unassisted | 7 / 0 | 220 | -15.9% | -6.6 min | -102 m | 0.0156 |
| core | completion vs baseline | 54 / 37 | 173 | +3.0% | +1.5 min | +7 m | 0.0929 |
| core | cruise vs completion | 46 / 53 | 174 | -3.5% | -8.1 min | -6 m | 0.547 |
| general | completion vs unassisted | 0 / 0 | 95 | -18.7% | -5.3 min | -114 m | 1 |
| general | completion vs baseline | 24 / 17 | 71 | +0.8% | +0.0 min | +16 m | 0.349 |
| general | cruise vs completion | 20 / 23 | 72 | +0.4% | -2.0 min | -20 m | 0.761 |
| familiar | completion vs unassisted | 14 / 0 | 735 | -12.7% | -6.2 min | -121 m | 0.000122 |
| familiar | completion vs baseline | 205 / 182 | 544 | +3.1% | +2.1 min | +6 m | 0.263 |
| familiar | cruise vs completion | 215 / 190 | 559 | -2.2% | -6.7 min | -11 m | 0.233 |

## Interpreting the scorecard

- A finish requires the correct waypoint sequence, arrival by the deadline and altitude above the floor. The audit checks the terminal outcome independently of the per-step reward. A landout or timeout costs the full deadline budget. See all outcomes in the [panel summary](summary.csv).
- Elapsed time measures simulated launch-to-finish seconds. Course speed divides nominal task distance by elapsed time. Sustained circling counts same-direction turns of at least 270° with at least 15° bank. Straight-on-course time requires less than 15° bank and ground track within 15° of the next turnpoint. Other manoeuvres fall into neither category.
- The paired test flips the sign of each discordant seed's completion difference. For paired weather variants, both versions of a course stay together. The comparisons describe fixed panels reused across studies. Checkpoint selection used separate validation seeds.
- Core and stress include 30 starts per condition. The shifted panel changes both the sky and the task families. The 1,248 familiar-family flights deliberately revisit known scenario distributions. The 57 measured wind profiles are paired with a log-wind control that matches the wind at 1,000 m. Lift and terrain remain simulated. [NOAA station archive](https://www.ncei.noaa.gov/pub/data/igra/data/data-y2d/USM00072210-data-beg2026.txt.zip)
- The aircraft-response test pairs 32 identical starts with and without kinetic/potential energy exchange. The negative control removes lift. These panels probe specific assumptions in the flight model. Aggregate finish rates do not establish real-aircraft performance.

## Reproduce

For the scored numerical environment on Apple Silicon, from the repository root:

```bash
uv venv --python 3.13.5 .venv-score
uv pip install --python .venv-score/bin/python -c docs/benchmark/macos-arm64-constraints.txt -e . --group dev
.venv-score/bin/python experiments/benchmark.py --jobs 8 --out experiments/results/release
.venv-score/bin/python experiments/benchmark_replays.py --scores experiments/results/release --out experiments/results/release/replays
```

Rendering requires FFmpeg. The runner verifies task and weather fingerprints across profiles.
An interrupted run can resume with the same command and output directory. The numerical runtime
matters for closed-loop trajectories. The [manifest](manifest.json) records the published run.

- [All flights, compressed CSV](flights.csv.gz) · [Panel outcomes](summary.csv) · [All conditions](conditions.csv)
- [All paired comparisons](pairs.csv) · [Paired replay cases](../../media/release/cases.json) · [Solo finishes and thermal-density replays in the project README](../../../README.md#watch-the-completion-pilot-fly)

To regenerate the solo gallery from the published scores, run the following from the repository root:

```bash
.venv-score/bin/python experiments/completion_replays.py --scores docs/benchmark/latest --out experiments/results/completion-gallery
```

Add `--only density-05`, `--only density-1` or `--only density-2` to render one density example.
