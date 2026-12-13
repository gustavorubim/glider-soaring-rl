# Horizontal wind and flight energy

The test removes thermals and all gusts and retains each of 29 measured July wind profiles. Rows share dates. Courses are 100–140 km. The ledger independently accumulates energy height from modeled drag, thermal lift, vertical gusts and the change in local horizontal wind. The signed horizontal term can be positive or negative. All quantities below are metres of energy height.

| Pilot | No-lift finishes | Landouts | Mean signed wind work | Largest signed wind input | Mean drag loss | Maximum running ledger error |
|---|---:|---:|---:|---:|---:|---:|
| pitch_cycle | 0/29 | 29 | -0.8 | 15.8 | 867.2 | 4.46e-12 |
| cap | 0/29 | 29 | -1.2 | 14.5 | 887.8 | 4.21e-12 |
| control.s711.k375000 | 0/29 | 29 | -1.4 | 14.3 | 889.7 | 5.12e-12 |
| windtrial_sonde_log_mix.s7601.k125000 | 0/29 | 29 | -1.1 | 15.0 | 888.8 | 6.14e-12 |
| divert_ppo.s2602.k250000 | 0/29 | 29 | -1.1 | 15.6 | 889.4 | 3.41e-12 |

The pitch-cycling control alternates full opposing speed commands every 15 seconds while steering toward the next waypoint. The other rows use their trained policy and the shared final-glide controller.

Eight ordinary changing-sky development flights per learned pilot were also replayed with the ledger and reproduced their physical endpoints. The accompanying CSV separates thermal lift, vertical gusts, wind shear and aerodynamic loss for each flight. This tests the implemented energy balance under these conditions.

[Per-flight ledger](development-wind-energy-episodes.csv) · [Full summary](development-wind-energy.json)
