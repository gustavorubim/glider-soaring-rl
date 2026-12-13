# Learned policy and final-glide guidance

Each pair uses identical weights and the same 35 shifted courses: the first five seeds in each of seven families. The general and speed policies were both fixed before these evaluations. The only change is whether the common whole-route final-glide controller can override the learned pilot when the remaining course is considered affordable.

| Pilot | Finishes, policy alone / guided | Landouts, alone / guided | Shared finishes | Guided time ratio | Guided circling difference, min |
|---|---:|---:|---:|---:|---:|
| cap | 13 / 13 | 22 / 22 | 13 | 0.855 | -3.8 |
| warm | 13 / 13 | 22 / 22 | 13 | 0.786 | -7.5 |
| terminal_clearance_strong.s7902.k500000 | 18 / 18 | 17 / 17 | 18 | 0.854 | -3.8 |
| control.s711.k375000 | 15 / 15 | 20 / 20 | 15 | 0.851 | -3.6 |

[Physical outcomes for every flight](locked-guidance-episodes.csv) · [Shared-finish, clearance and deadline measurements](locked-guidance.json)
