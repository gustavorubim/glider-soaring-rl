# July wind-profile comparison

Each policy flew 29 courses twice, once with the measured altitude-dependent wind and once with a log profile matched at 1 km. Both runs used the same launch, thermal layout and cloud cues. Wind changes with altitude can affect both glide performance and thermal drift. The two profile versions share a date and course. Weather on successive dates may be correlated.

| Training condition | Seed | Measured wind finishes | Log-profile finishes | Measured-only / log-only finishes |
|---|---:|---:|---:|---:|
| Capped reference | — | 9/29 | 13/29 | 0 / 4 |
| Warm start | — | 9/29 | 12/29 | 2 / 5 |
| Training parent | — | 8/29 | 13/29 | 1 / 6 |
| Measured-profile mix | 7601 | 9/29 | 13/29 | 1 / 5 |
| Log-profile mix matched at 1 km | 7601 | 10/29 | 12/29 | 1 / 3 |
| Synthetic mixed weather | 7601 | 9/29 | 11/29 | 0 / 2 |
| Measured-profile mix | 7602 | 9/29 | 12/29 | 2 / 5 |
| Log-profile mix matched at 1 km | 7602 | 12/29 | 11/29 | 3 / 2 |
| Synthetic mixed weather | 7602 | 8/29 | 11/29 | 1 / 4 |

All six trained policies are evaluated at the scheduled 500k-step checkpoint. The separately selected 125k ranking checkpoint is outside this fixed-budget comparison. The September–October transfer flights remain reserved for the locked policies.

Measured-wind training finished 9/29 in both training seeds. Its synthetic controls finished 9/29 and 8/29. Training on the speed-matched log wind finished 10/29 and 12/29. These 29 development days do not establish that matching the full measured wind profile improves training.

The per-day table also reports the RMS difference between the measured and matched log wind vectors from 300 to 1,800 m. The exploratory association with the change in the number of finishers across the nine policies uses a single row per date.

[All policy outcomes](july-policies.csv) · [Matched launch days](july-sounding-days.csv) · [Day-level association](july-wind-analysis.json) · [Original wind data and filtering](../overnight-generalization.md#observed-florida-wind-profiles)
