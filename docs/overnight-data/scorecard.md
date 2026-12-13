# Overnight flying results

Locked checkpoint: `terminal_clearance_strong.s7902.k500000`. Recommendation: **research candidate only**.

| Panel | Pilot | Finished | Landouts | Timeouts | Reserve-preserving finishes | Mean low seconds per launch |
|---|---|---:|---:|---:|---:|---:|
| core | cap | 210/360 | 148 | 2 | 189 | 121.3 |
| core | warm | 214/360 | 144 | 2 | 198 | 126.1 |
| core | terminal_clearance_strong.s7902.k500000 | 220/360 | 138 | 2 | 198 | 126.2 |
| stress | cap | 14/150 | 136 | 0 | 10 | 259.4 |
| stress | warm | 13/150 | 136 | 1 | 7 | 238.3 |
| stress | terminal_clearance_strong.s7902.k500000 | 13/150 | 137 | 0 | 12 | 284.7 |
| general | cap | 88/210 | 122 | 0 | 75 | 162.0 |
| general | warm | 93/210 | 117 | 0 | 84 | 150.4 |
| general | terminal_clearance_strong.s7902.k500000 | 92/210 | 118 | 0 | 82 | 179.7 |
| streets | cap | 44/120 | 76 | 0 | 37 | 171.9 |
| streets | warm | 41/120 | 79 | 0 | 35 | 177.7 |
| streets | terminal_clearance_strong.s7902.k500000 | 48/120 | 72 | 0 | 38 | 166.2 |
| polar | cap | 18/60 | 42 | 0 | 15 | 228.8 |
| polar | warm | 30/60 | 30 | 0 | 26 | 163.7 |
| polar | terminal_clearance_strong.s7902.k500000 | 29/60 | 31 | 0 | 27 | 163.8 |
| soundings | cap | 38/114 | 76 | 0 | 33 | 180.4 |
| soundings | warm | 39/114 | 75 | 0 | 34 | 176.6 |
| soundings | terminal_clearance_strong.s7902.k500000 | 37/114 | 76 | 1 | 33 | 181.8 |

| Panel | Compared with | Candidate-only / reference-only finishes | Paired sign p | Relative elapsed time on shared finishes |
|---|---|---:|---:|---:|
| core | cap | 53 / 43 | 0.358 | 0.971× |
| core | warm | 50 / 44 | 0.606 | 0.948× |
| stress | cap | 7 / 8 | 1 | 0.975× |
| stress | warm | 7 / 7 | 1 | 0.919× |
| general | cap | 27 / 23 | 0.672 | 0.994× |
| general | warm | 21 / 22 | 1 | 0.988× |
| streets | cap | 19 / 15 | 0.61 | 0.961× |
| streets | warm | 18 / 11 | 0.283 | 0.950× |
| polar | cap | 14 / 3 | 0.00586 | 0.981× |
| polar | warm | 6 / 7 | 1 | 1.007× |
| soundings | cap | 11 / 12 | 1 | 0.961× |
| soundings | warm | 11 / 13 | 0.817 | 0.990× |

### Flight efficiency on shared finishes

Each entry is the mean candidate minus reference difference on the same completed courses. Course speed uses nominal course length divided by elapsed time. Straight flight means bank below 15° and ground track within 15° of the next waypoint. Circling requires at least 270° in one direction at 15° bank or more.

| Panel | Reference | Shared finishes | Elapsed min | Circling min | Straight share, pp | Course speed, km/h | Flown km | Lowest altitude, m |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| core | cap | 167 | -5.3 | -5.3 | +0.5 | +2.0 | -7.3 | -14.6 |
| core | warm | 170 | -9.8 | -8.9 | +2.3 | +2.9 | -14.0 | -13.1 |
| stress | cap | 6 | -5.3 | -11.4 | -0.9 | +1.2 | -10.6 | +31.3 |
| stress | warm | 6 | -34.4 | -42.4 | +3.4 | +3.4 | -44.9 | +87.5 |
| general | cap | 65 | -1.2 | -2.1 | +0.5 | +0.5 | -2.6 | +16.8 |
| general | warm | 71 | -2.5 | -3.8 | +2.1 | +0.9 | -4.9 | +1.2 |
| streets | cap | 29 | -1.9 | -2.6 | +0.8 | +2.9 | -3.2 | -41.5 |
| streets | warm | 30 | -4.9 | -4.2 | +3.6 | +3.2 | -7.2 | +6.2 |
| polar | cap | 15 | -2.0 | -1.8 | +2.1 | +1.2 | -3.5 | +36.2 |
| polar | warm | 23 | -1.2 | -4.1 | +1.4 | +0.0 | -5.0 | +36.8 |
| soundings | cap | 26 | -4.2 | -7.9 | +1.1 | +2.4 | -6.7 | +25.5 |
| soundings | warm | 26 | -2.6 | -11.2 | +2.8 | +1.0 | -6.6 | +33.3 |

The paired intervals, independent geometry/energy checks, external domains, raw PPO and repeat-seed results are in [the qualification record](qualification.json). The first eligible seed with each illustrated discordant outcome is shown. The typical shared finish is nearest the median elapsed-time ratio.

- [core-gain.gif](../media/overnight_general/core-gain.gif) — boss, seed 39002
- [core-loss.gif](../media/overnight_general/core-loss.gif) — boss, seed 39004
- [general-gain.gif](../media/overnight_general/general-gain.gif) — night:combined@shifted, seed 4905019
- [general-loss.gif](../media/overnight_general/general-loss.gif) — night:combined@shifted, seed 4905021
- [streets-gain.gif](../media/overnight_general/streets-gain.gif) — night:many@streets, seed 5503003
- [typical-core-finish.gif](../media/overnight_general/typical-core-finish.gif) — width_450m, seed 47004
- [first-transfer-sounding.gif](../media/overnight_general/first-transfer-sounding.gif) — night:ordinary@sonde_test, seed 7500000

[All sealed episodes](sealed-episodes.csv) · [Condition scores](conditions.csv) · [Training jobs](training.csv) · [Protocol](../overnight-generalization.md)
