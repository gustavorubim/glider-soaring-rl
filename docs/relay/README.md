# Can a learned selector choose the right pilot?

**Keep the existing pilots.** The best new selector finished 61.8%,
below the 80% target. No method reached the 60% continuous reserve target.
The [rules](protocol.md) were fixed before training. This is a simulation study.

![Matched completion and continuous reserve by comparison panel](comparison.png)

## 48 forecast-sized tasks on 24 dates

| Pilot | Finishes | Kept 300 m | Floor exits | Course speed vs Cockpit |
|---|---:|---:|---:|---:|
| Autonomous | 32/48 | 25 | 16 | −0.55 km/h |
| Cockpit SAC | 31/48 | 24 | 17 | Reference |
| Strategic PPO | 87/144 | 62 | 57 | +2.81 km/h |
| Mixed PPO | 95/144 | 68 | 49 | +1.74 km/h |
| Preflight | 61.1% | 41.0% | 38.9% | +2.17 km/h |
| Switch | 88/144 | 67 | 56 | +1.13 km/h |
| Randomized | 89/144 | 65 | 55 | +2.11 km/h |

No timeouts. Speed is paired on shared finishes with Cockpit. Preflight
selects a pilot family and averages that family's seeds within each flight,
so its rates have fractional counts. Randomized minus Cockpit completion
was −2.8 points (95% paired date interval −11.1 to +5.6). Intervals
describe date variation for these trained policies. [All panels](summary.csv)
and [10,000 paired date resamples](intervals.csv).

## What the selectors did

The preflight model uses early weather and route features. A ridge model
predicts a score per family. Twelve settings used four penalties and
three reserve weights. Hold out each 2023 date in turn and select on
finishes plus half a reserve finish across 105 development tasks.
[Selected rule and all scores](plan.json). The selected model used penalty
1 and zero extra reserve weight. Its 30 date choices were 14 Mixed,
8 Strategic, 5 Cockpit and 3 Autonomous.

The in-flight PPO policy observes 116 cockpit values including the
one-second motor's command and preflight context. It picks a pilot
every 32 seconds. All choices share the tactical motor history.
Cockpit updates every four seconds when selected. The two managers
use their matching seed. Each variant trained three seeds with 4,096
decisions each. Randomized training draws five normal slots and one
slot per [perturbation](../altair/README.md#simulator-audit), including
the combined case, with equal slot probability. Only the selector learns.

| Training seed | Switch finishes / reserve | Randomized finishes / reserve |
|---|---:|---:|
| 461000000 | 34 / 25 | 34 / 22 |
| 462000000 | 25 / 21 | 22 / 16 |
| 463000000 | 29 / 21 | 33 / 27 |

The standard selector never switched during 111 of 144 flights. Its last
seed always used Strategic. The randomized selector stayed with one pilot
on 86 flights. Its middle seed changed pilots 702 times and finished only
22 flights. More changes alone give no clear advantage.

Across the eight frozen checkpoints at least one finished 47 of 48 tasks.
That retrospective union is unavailable in flight. A useful next test is
to compare multiple continuations from identical development states and
train a predictor of each choice's future reserve and progress. Keep the
evaluation flights out of that training set.

## Scope and reproduction

[Controls](controls.csv) and [switches](switches.csv) contain 1,092 audited
flights. Weather dates and task declarations come from the existing
[Florida schedule](../altair/schedule.csv). Only simulator draws are fresh.
The 24 combined tests reuse the first normal draw with altered instruments,
clouds, thermal fields and drag. The six confirmation cases are too few
to establish transfer. No independent region was tested.

Use a fresh checkout with the repository environment and the commands
in the [experiment log](../../experiments/EXPERIMENTS.md). CPU workers
use one Torch thread each. [Checkpoint hashes](training.json) identify
local training outputs. No released weights changed.
