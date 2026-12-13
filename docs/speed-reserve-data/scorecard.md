# Speed and clearance scorecard

All comparisons use the same task seeds within each row. Successful flights can still cross the 300 m reserve. Each failed flight is charged a full task deadline in the final column.

## Core tasks

| Policy | Finished | Landouts | Timeouts | Finishes always ≥300 m | Flights below 300 m | Mean seconds below 300 m per launch | Time below 300 m | Deadline fraction including failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Incumbent PPO | 213/360 | 136 | 11 | 192 | 159 | 109.6 | 1.25% | 0.848 |
| Final glide | 220/360 | 136 | 4 | 198 | 159 | 109.6 | 1.37% | 0.791 |
| Whole-route glide | 222/360 | 136 | 2 | 200 | 159 | 109.6 | 1.40% | 0.770 |

| Comparison | Shared finishes | Mean minutes saved | Mean time saved (95% interval) | Mean circling minutes saved | Straight-on-course time (pp) | Finishes gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| Final glide vs incumbent | 213 | 20.6 | 12.0% (10.9–13.1%) | 6.5 | +5.9 | 7 / 0 |
| Whole-route glide vs incumbent | 213 | 25.9 | 16.4% (15.3–17.4%) | 7.4 | +8.9 | 9 / 0 |
| Whole-route vs final glide | 220 | 5.5 | 4.9% (4.0–6.0%) | 0.9 | +3.0 | 2 / 0 |

## Stress tasks

| Policy | Finished | Landouts | Timeouts | Finishes always ≥300 m | Flights below 300 m | Mean seconds below 300 m per launch | Time below 300 m | Deadline fraction including failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Incumbent PPO | 17/150 | 131 | 2 | 9 | 139 | 248.7 | 4.17% | 0.968 |
| Final glide | 17/150 | 131 | 2 | 9 | 139 | 248.7 | 4.25% | 0.965 |
| Whole-route glide | 17/150 | 131 | 2 | 9 | 139 | 248.7 | 4.25% | 0.964 |

| Comparison | Shared finishes | Mean minutes saved | Mean time saved (95% interval) | Mean circling minutes saved | Straight-on-course time (pp) | Finishes gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| Final glide vs incumbent | 17 | 15.8 | 3.8% (2.2–5.8%) | 5.9 | +2.3 | 0 / 0 |
| Whole-route glide vs incumbent | 17 | 16.3 | 4.4% (2.4–6.4%) | 5.9 | +2.6 | 0 / 0 |
| Whole-route vs final glide | 17 | 0.5 | 0.6% (0.0–1.7%) | 0.0 | +0.3 | 0 / 0 |

## Smaller held-out panel

| Policy | Finished | Landouts | Timeouts | Finishes always ≥300 m | Flights below 300 m | Mean seconds below 300 m per launch | Time below 300 m | Deadline fraction including failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Incumbent PPO | 66/120 | 48 | 6 | 59 | 56 | 118.1 | 1.32% | 0.860 |
| Altitude-band cruise | 54/120 | 66 | 0 | 43 | 77 | 163.5 | 2.94% | 0.780 |
| Clock + reserve PPO, seed 1 | 70/120 | 41 | 9 | 63 | 49 | 115.5 | 1.24% | 0.857 |
| Control PPO, seed 1 | 79/120 | 37 | 4 | 73 | 43 | 78.6 | 0.86% | 0.846 |

| Comparison | Shared finishes | Mean minutes saved | Mean time saved (95% interval) | Mean circling minutes saved | Straight-on-course time (pp) | Finishes gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| Early cruise vs incumbent | 40 | 55.5 | 32.5% (29.4–35.5%) | 13.1 | +24.3 | 14 / 26 |
| Early cruise vs final glide | 44 | 37.2 | 24.5% (21.1–28.0%) | 6.8 | +18.5 | 10 / 27 |
| Reserve PPO vs same-seed PPO control | 59 | -1.2 | -1.6% (-5.3–1.9%) | -3.6 | +0.2 | 11 / 20 |

## Validation

The whole-route follow-up was outside the original candidate selection.

| Policy | Finished / 48 | Landouts | Reserve-preserving finishes | Seconds below reserve | Below-reserve time | Time saved on common finishes | Circling minutes saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clock PPO, seed 0 | 28 | 16 | 25 | 5449 | 1.00% | -7.9% | -12.3 |
| Clock PPO, seed 1 | 27 | 16 | 21 | 6933 | 1.27% | -7.2% | -1.5 |
| Control PPO, seed 0 | 28 | 16 | 24 | 4974 | 0.95% | -9.8% | -4.7 |
| Control PPO, seed 1 | 26 | 21 | 24 | 6251 | 1.43% | 0.1% | 5.4 |
| Altitude-band cruise | 20 | 28 | 17 | 8560 | 2.59% | 28.3% | 6.6 |
| Final glide | 37 | 11 | 36 | 2530 | 0.52% | 13.0% | 8.7 |
| Incumbent PPO | 37 | 11 | 36 | 2530 | 0.47% | 0.0% | 0.0 |
| Clock + reserve PPO, seed 0 | 27 | 18 | 27 | 4293 | 0.84% | -1.8% | -8.9 |
| Reserve PPO 0 + final glide | 29 | 18 | 29 | 4293 | 0.91% | 6.8% | -1.9 |
| Clock + reserve PPO, seed 1 | 34 | 13 | 31 | 5156 | 0.98% | -2.1% | 1.5 |
| Reserve PPO 1 + final glide | 35 | 13 | 32 | 5089 | 1.06% | 9.7% | 5.2 |
| Whole-route glide | 37 | 11 | 36 | 2530 | 0.52% | 14.5% | 8.9 |

## Each held-out condition

| Condition | Incumbent finishes | Final-glide finishes | Route-glide finishes | Final time saved | Route time saved | Route circling minutes saved |
|---|---:|---:|---:|---:|---:|---:|
| boss | 21 | 21 | 21 | 9.9% | 11.9% | 5.4 |
| dens_2 | 17 | 18 | 18 | 12.0% | 14.4% | 6.4 |
| dens_1 | 5 | 5 | 5 | 5.4% | 9.0% | 4.0 |
| dens_0.5 | 3 | 3 | 3 | 14.4% | 14.4% | 3.8 |
| width_250m | 29 | 29 | 30 | 13.8% | 20.0% | 11.0 |
| width_450m | 26 | 30 | 30 | 18.8% | 29.3% | 11.2 |
| wind_0 | 23 | 24 | 24 | 11.7% | 14.8% | 7.0 |
| wind_2 | 23 | 23 | 23 | 8.9% | 10.5% | 6.4 |
| wind_4 | 4 | 5 | 5 | 4.0% | 4.0% | 2.8 |
| km_50 | 24 | 24 | 25 | 16.1% | 26.6% | 4.5 |
| km_100 | 20 | 20 | 20 | 10.4% | 11.3% | 6.4 |
| km_200 | 18 | 18 | 18 | 5.7% | 5.7% | 8.5 |
| dens_0.25 | 0 | 0 | 0 | — | — | — |
| dens_0.12 | 0 | 0 | 0 | — | — | — |
| width_100m | 6 | 6 | 6 | 3.8% | 5.4% | 2.2 |
| wind_6 | 0 | 0 | 0 | — | — | — |
| km_300 | 11 | 11 | 11 | 3.8% | 3.8% | 7.9 |

## Fresh nominal tasks

Each row uses seeds 880000–880029. The second simulator is PR 14 at ed8c29a.

| Policy | Finished | Landouts | Timeouts | Finishes always ≥300 m | Flights below 300 m | Mean seconds below 300 m per launch | Time below 300 m | Deadline fraction including failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main, Final glide | 24/30 | 6 | 0 | 21 | 9 | 70.1 | 0.72% | 0.733 |
| main, Incumbent PPO | 24/30 | 6 | 0 | 21 | 9 | 70.1 | 0.66% | 0.786 |
| main, Whole-route glide | 24/30 | 6 | 0 | 21 | 9 | 70.1 | 0.72% | 0.724 |
| pr14, Final glide | 21/30 | 9 | 0 | 19 | 11 | 88.2 | 0.86% | 0.793 |
| pr14, Incumbent PPO | 20/30 | 9 | 1 | 18 | 11 | 88.2 | 0.79% | 0.851 |
| pr14, Whole-route glide | 21/30 | 9 | 0 | 19 | 11 | 88.2 | 0.86% | 0.787 |

| Comparison | Shared finishes | Mean minutes saved | Mean time saved (95% interval) | Mean circling minutes saved | Straight-on-course time (pp) | Finishes gained / lost |
|---|---:|---:|---:|---:|---:|---:|
| main, Final glide vs incumbent | 24 | 17.5 | 8.6% (6.0–11.3%) | 5.4 | +5.3 | 0 / 0 |
| main, Whole-route glide vs incumbent | 24 | 19.6 | 10.2% (7.4–13.3%) | 5.7 | +6.3 | 0 / 0 |
| pr14, Final glide vs incumbent | 20 | 22.0 | 10.3% (7.3–13.5%) | 4.3 | +4.9 | 1 / 0 |
| pr14, Whole-route glide vs incumbent | 20 | 23.5 | 11.2% (8.2–14.4%) | 4.4 | +5.3 | 1 / 0 |

## What a higher reserve changes

These are the same 30 fresh main-simulator tasks. Each policy is evaluated against the reserve in its row. AGL is height above ground.

| Target | Policy | Finished | Finishes always above target | Seconds below target per launch | Mean time saved | Median arrival AGL on paired finishes |
|---|---|---:|---:|---:|---:|---:|
| 300 m | Incumbent PPO | 24/30 | 21 | 70.1 | 0.0% | 833 m |
| 300 m | Whole-route glide | 24/30 | 21 | 70.1 | 10.2% | 495 m |
| 500 m | Incumbent PPO | 24/30 | 17 | 258.1 | 0.0% | 833 m |
| 500 m | Whole-route glide | 24/30 | 17 | 258.1 | 5.8% | 684 m |

Time-saving intervals use 10,000 paired bootstrap resamples within bucket on common finishes. The interval conditions on those finishes. Completion and clearance counts include all flights.

[Full metrics](report.json) · [Primary test flights](test.csv) · [Whole-route flights](route_test.csv) · [Fresh flights](fresh.csv) · [Training runs](training.csv) · [Validation selection](selection.json)

## Replays

- [Typical held-out flight](../media/speed_reserve/typical-route.gif)
- [Whole-route versus final-leg guidance through a turnpoint](../media/speed_reserve/before-final.gif)
- [A straight-cruise failure](../media/speed_reserve/cruise-landout.gif)
- [Median validation saving](../media/speed_reserve/validation-median.gif)

[Matched flight details](flights.csv) · [500 m sensitivity flights](reserve500.csv) ·
[Commands and study protocol](../../experiments/EXPERIMENTS.md#speed-with-a-ground-clearance-reserve)
