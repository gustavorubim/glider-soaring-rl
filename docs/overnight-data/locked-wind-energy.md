# Horizontal wind and flight energy

The test removes thermals and all gusts and retains each of 29 measured July wind profiles. Rows share dates. Courses are 100–140 km. The ledger independently accumulates energy height from modeled drag, thermal lift, vertical gusts and the change in local horizontal wind. The signed horizontal term can be positive or negative. All quantities below are metres of energy height.

| Pilot | No-lift finishes | Landouts | Mean signed wind work | Largest signed wind input | Mean drag loss | Maximum running ledger error |
|---|---:|---:|---:|---:|---:|---:|
| cap | 0/29 | 29 | -1.2 | 14.5 | 887.8 | 4.21e-12 |
| control.s711.k375000 | 0/29 | 29 | -1.4 | 14.3 | 889.7 | 5.12e-12 |
| terminal_clearance_strong.s7902.k500000 | 0/29 | 29 | -1.3 | 14.4 | 887.7 | 5.34e-12 |

Eight ordinary changing-sky development flights per learned pilot were also replayed with the ledger and reproduced their physical endpoints. The accompanying CSV separates thermal lift, vertical gusts, wind shear and aerodynamic loss for each flight. This tests the implemented energy balance under these conditions.

[Per-flight ledger](locked-wind-energy-episodes.csv) · [Full summary](locked-wind-energy.json)
