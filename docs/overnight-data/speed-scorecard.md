# Speed alternative

Precommitted checkpoint `control.s711.k375000`. **Research candidate only.**

Each row compares the speed alternative to the reference on identical courses and weather. Elapsed time and circling are paired only on shared finishes.

| Panel | Reference | Speed pilot finishes | Reference finishes | Landouts, speed / ref | Reserve finishes, speed / ref | Shared finishes | Elapsed ratio | Circling difference, min | Paired p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| general | cap | 89/210 | 88/210 | 121 / 122 | 86 / 75 | 67 | 0.977× | -3.3 | 1 |
| general | warm | 89/210 | 93/210 | 121 / 117 | 86 / 84 | 72 | 0.978× | -4.2 | 0.627 |
| general | terminal_clearance_strong.s7902.k500000 | 89/210 | 92/210 | 121 / 118 | 86 / 82 | 70 | 0.992× | -1.5 | 0.755 |
| core | cap | 193/360 | 210/360 | 167 / 148 | 166 / 189 | 155 | 0.969× | -4.1 | 0.0966 |
| core | warm | 193/360 | 214/360 | 167 / 144 | 166 / 198 | 153 | 0.954× | -7.8 | 0.046 |
| core | terminal_clearance_strong.s7902.k500000 | 193/360 | 220/360 | 167 / 138 | 166 / 198 | 160 | 1.001× | +0.7 | 0.0067 |
| stress | cap | 16/150 | 14/150 | 134 / 136 | 8 / 10 | 5 | 0.898× | -19.0 | 0.824 |
| stress | warm | 16/150 | 13/150 | 134 / 136 | 8 / 7 | 4 | 0.844× | -75.4 | 0.664 |
| stress | terminal_clearance_strong.s7902.k500000 | 16/150 | 13/150 | 134 / 137 | 8 / 12 | 3 | 0.956× | -12.6 | 0.678 |
| streets | cap | 41/120 | 44/120 | 79 / 76 | 35 / 37 | 27 | 0.965× | -2.6 | 0.712 |
| streets | warm | 41/120 | 41/120 | 79 / 79 | 35 / 35 | 23 | 0.955× | -3.9 | 1 |
| streets | terminal_clearance_strong.s7902.k500000 | 41/120 | 48/120 | 79 / 72 | 35 / 38 | 26 | 0.974× | +0.4 | 0.313 |
| polar | cap | 20/60 | 18/60 | 40 / 42 | 19 / 15 | 11 | 0.957× | -2.2 | 0.795 |
| polar | warm | 20/60 | 30/60 | 40 / 30 | 19 / 26 | 17 | 1.008× | -4.3 | 0.0195 |
| polar | terminal_clearance_strong.s7902.k500000 | 20/60 | 29/60 | 40 / 31 | 19 / 27 | 15 | 1.005× | +1.0 | 0.0312 |
| soundings | cap | 31/114 | 38/114 | 83 / 76 | 26 / 33 | 24 | 0.959× | -6.6 | 0.232 |
| soundings | warm | 31/114 | 39/114 | 83 / 75 | 26 / 34 | 22 | 0.969× | -9.3 | 0.169 |
| soundings | terminal_clearance_strong.s7902.k500000 | 31/114 | 37/114 | 83 / 76 | 26 / 33 | 22 | 1.014× | +1.0 | 0.329 |

Seed 40019 in dens_2 is the shared core finish nearest the median time ratio. [Replay](../media/overnight_general/locked-speed-comparison.gif)

[Nomination](speed-nomination.json) · [Complete qualification with independent training repeats](speed-qualification.json) · [All speed-alternative flights](speed-alternative-episodes.csv)
