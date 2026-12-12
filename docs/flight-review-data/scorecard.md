# Flight performance on the Mac

Each cell reports completed tasks from a fresh same-machine replay. The incumbent is replayed on both simulators. Both newly trained policies fly the revised simulator.

| Flying condition | Incumbent on main | Incumbent on revised simulator | Clean retrain | Validation pick |
|---|---:|---:|---:|---:|
| boss | 21/30 | 18/30 | 0/30 | 22/30 |
| dens_2 | 17/30 | 21/30 | 0/30 | 16/30 |
| dens_1 | 5/30 | 8/30 | 1/30 | 3/30 |
| dens_0.5 | 3/30 | 3/30 | 1/30 | 4/30 |
| width_250m | 29/30 | 27/30 | 0/30 | 27/30 |
| width_450m | 26/30 | 29/30 | 0/30 | 28/30 |
| wind_0 | 23/30 | 24/30 | 0/30 | 24/30 |
| wind_2 | 23/30 | 13/30 | 0/30 | 23/30 |
| wind_4 | 4/30 | 1/30 | 0/30 | 4/30 |
| km_50 | 24/30 | 21/30 | 0/30 | 25/30 |
| km_100 | 20/30 | 22/30 | 0/30 | 19/30 |
| km_200 | 18/30 | 16/30 | 0/30 | 13/30 |
| core | 213/360 | 203/360 | 2/360 | 208/360 |
| dens_0.25 | 0/30 | 1/30 | 1/30 | 0/30 |
| dens_0.12 | 0/30 | 0/30 | 0/30 | 1/30 |
| width_100m | 6/30 | 4/30 | 2/30 | 3/30 |
| wind_6 | 0/30 | 0/30 | 0/30 | 0/30 |
| km_300 | 11/30 | 10/30 | 0/30 | 10/30 |
| stress | 17/150 | 15/150 | 3/150 | 14/150 |

## Endings

| Policy and simulator | Core finishes / 360 | Core landouts | Core timeouts | Stress finishes / 150 | Stress landouts | Stress timeouts |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent on main | 213 | 136 | 11 | 17 | 131 | 2 |
| Incumbent on revised simulator | 203 | 147 | 10 | 15 | 134 | 1 |
| Clean 750k cap stage | 2 | 79 | 279 | 3 | 117 | 30 |
| Validation-selected warm start | 208 | 145 | 7 | 14 | 136 | 0 |

## Training comparisons

| Training arm | Core / 120, seeds 0 / 1 | Stress / 50, seeds 0 / 1 | Core timeouts, seeds 0 / 1 |
|---|---:|---:|---:|
| Main training | 68 / 63 | 5 / 3 | 2 / 4 |
| Revised aircraft, historical deadline bootstrap | 65 / 69 | 6 / 3 | 9 / 2 |
| Revised aircraft and terminal deadline, capped reward | 65 / 69 | 6 / 3 | 9 / 2 |
| Revised aircraft and terminal deadline, discounted shaping | 73 / 65 | 4 / 5 | 5 / 1 |

Each seed saw the same 170 revised-simulator evaluation tasks.

## Paired finishes

Each row compares the same 360 core or 150 stress tasks. The p-value is a two-sided exact sign test on discordant finishes. Comparisons are descriptive across many conditions.

| Reference → candidate | Core reference only / candidate only | Core p | Stress reference only / candidate only | Stress p |
|---|---:|---:|---:|---:|
| Incumbent on main → Incumbent on revised simulator | 52 / 42 | 0.353 | 10 / 8 | 0.815 |
| Incumbent on revised simulator → Clean 750k cap stage | 201 / 0 | 6.22e-61 | 15 / 3 | 0.00754 |
| Incumbent on revised simulator → Validation-selected warm start | 49 / 54 | 0.694 | 10 / 9 | 1 |
| Incumbent on main → Validation-selected warm start | 54 / 49 | 0.694 | 13 / 10 | 0.678 |

## Validation selection

| Capped reward variant | Training seed | Validation finishes / 80 | Mean progress |
|---|---:|---:|---:|
| corrected | 0 | 34 | 70.0% |
| corrected | 1 | 36 | 71.4% |
| corrected_pbrs | 0 | 30 | 65.5% |
| corrected_pbrs | 1 | 31 | 65.2% |

The clean retrain followed the fixed step counts in the README. Validation selected a separate 250k warm-start checkpoint.

## Audit files

- [Benchmark episodes](episodes.csv) and [input fingerprints and seed ranges](inputs.csv)
- [Validation episodes](validation.csv), [selection](selection.json) and [training curves](training.csv)
- [Packaged checkpoint checksums](checkpoints.csv) and [paired lift measurements](lift-audit.csv)
- [Flights shown in the GIFs](flights.csv) and [performance figures](../media/flight_review/)

The per-episode table includes the smaller fixed-checkpoint comparison panels and diagnostic
replays. The same task can occur in several arms. The script that renders the completion and
quality figures is `experiments/flight_review_figures.py`.
