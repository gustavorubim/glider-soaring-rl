# Does the faster pilot still finish when acceleration costs altitude?

On the 32 reference-weather development courses, changing only the simulated aircraft response reversed the clearance-trained pilot's completion advantage over capped PPO. Both pilots saw the same courses, thermals, clouds, launch conditions and wind for each comparison. The eight starts in each of the four weather families were specified before the flights.

| Pilot | Reference finishes / 32 | Energy-exchanging finishes / 32 | Reserve finishes, reference → coupled | Coupled-only / reference-only finishes | Coupled elapsed ratio on shared finishes |
|---|---:|---:|---:|---:|---:|
| Capped reference | 19 | 16 | 17 → 13 | 4 / 7 | 1.161 |
| Warm reference | 22 | 20 | 19 → 18 | 4 / 6 | 1.043 |
| Frozen speed candidate | 22 | 19 | 19 → 16 | 1 / 4 | 1.126 |
| Clearance-trained candidate | 22 | 13 | 22 → 12 | 1 / 10 | 1.169 |

The original response caps the change in airspeed at 2 m/s per second and integrates vertical speed trapezoidally. The coupled response caps the change at 0.8 m/s per second and exchanges altitude for kinetic energy. It integrates the resulting total-energy budget per step. Both use the same lift-limited polar. The 0.8 m/s² command limit is a simulation assumption. The study did not fit the speed controller to an ASK-21 flight recording. All 128 original-response replays reproduced the recorded endpoints. Every coupled flight passed the independent per-step energy check. [All 256 flights](static-airframe-episodes.csv) · [Paired comparisons](static-airframe-development.json)

## Across the full development ranking

The other 48 courses already use the coupled response. Combining those archived flights with the new 32 per pilot gives the following results over all 80 courses. The 48 shared rows count once in each scenario.

| Pilot | Finishes from the original benchmark / 80 | Finishes with coupled response throughout / 80 | Reserve finishes with coupled response throughout | Elapsed ratio vs capped on shared coupled finishes |
|---|---:|---:|---:|---:|
| Capped reference | 38 | 35 | 30 | 1.000 |
| Warm reference | 42 | 40 | 36 | 1.026 |
| Frozen speed candidate | 45 | 42 | 35 | 0.967 |
| Clearance-trained candidate | 51 | 42 | 37 | 0.984 |

The clearance-trained pilot still finishes seven more courses than capped PPO across the full ranking, with a smaller time advantage of 1.6% on shared finishes. It ties the separately nominated speed candidate on completion and has two more reserve-preserving finishes. The test changes both response time and vertical integration, so the original paired comparison cannot attribute the loss to a single physical mechanism. [Scores, paired changes and source hashes](all-coupled-development.json)

## Same weights on one 54 km course

Seed 3300000 was the first by seed number among the ten original-response
finishes that became failures. With the original response, the pilot completed
the course in 65.2 minutes, spent 13.3 minutes circling and stayed above 594 m.
With the coupled response, it landed out at 31.5 minutes after 1.4 minutes of
circling. The glider, pilot weights, launch and weather are matched apart from
the stated speed and altitude update. [Paired flight replay](../media/overnight_general/reference-aircraft.gif)

## Which part of the response changed completion?

Two PPO pilots each flew all four combinations on the same 32 development
courses. The original and fully coupled arms reproduced the earlier study on
the scored endpoint fields for every flight. Counts in parentheses are finishes
that maintained the 300 m reserve throughout.

| Vertical update | Airspeed change limit | Capped PPO finishes (reserve) | Clearance-trained finishes (reserve) |
|---|---:|---:|---:|
| Original | 2.0 m/s² | 19 (17) | 22 (22) |
| Original | 0.8 m/s² | 19 (19) | 19 (19) |
| Energy exchange | 2.0 m/s² | 6 (6) | 9 (7) |
| Energy exchange | 0.8 m/s² | 16 (13) | 13 (12) |

At the faster acceleration limit, switching to the energy-based altitude update
lost 13 finishes for each policy and gained none. At the slower acceleration
limit, it cost the clearance pilot six finishes net, with two gains and eight
losses. The slower response alone cost it three finishes net under the original
altitude update. The two settings interact. These tests isolate the vertical
update as implemented, which changes both the kinetic-energy accounting and the
integration of vertical speed. [All 256 flights](response-factors-episodes.csv) ·
[Paired effects at each fixed setting](response-factors-development.json)

## Does training with the coupled response recover the loss?

Both independent seeds continued from clearance seed 7902 for a fixed 250k
steps. Within each seed the training config, source and parent weights matched
apart from the aircraft setting. All rows below are flown with coupled physics
at evaluation. Each model flew the original 32 starts and 32 new starts from
the same weather families. Counts in parentheses are reserve-preserving finishes.

| Training pilot | Original 32 courses | Fresh 32 courses |
|---|---:|---:|
| Starting clearance pilot | 13 (12) | 14 (12) |
| Seed 9501, usual mixed training | 16 (13) | 16 (15) |
| Seed 9501, all training flights coupled | 16 (13) | 17 (17) |
| Seed 9502, usual mixed training | 17 (15) | 23 (19) |
| Seed 9502, all training flights coupled | 19 (18) | 20 (18) |

All four continuations improved completion over the same starting weights in
both sets. On the fresh courses, using coupled physics throughout training
gained one finish in seed 9501 and lost three in seed 9502 compared with its
matched control. The result supports further training from this checkpoint.
It gives no consistent completion advantage to forcing coupled physics across
all training skies. [All matched outcomes, safe finishes and time ratios](response-training-transfer.json) ·
[320 physical flights](response-training-episodes.csv)
