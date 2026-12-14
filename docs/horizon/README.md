# Horizon · Regional preflight and recurrent PPO

[Open the offline preflight viewer](preflight.html) · [Study protocol](protocol.md) · [Paired results](paired.csv) · [Reproduce offline](../../experiments/README.md#regional-preflight-and-recurrent-training)

## Decision

**Keep autonomous PPO as the default and cockpit SAC as the comparison.**
Neither new policy met the [promotion criteria](gates.csv). Keep the regional
forecast and map for experiments. Continue using the fixed 60 km comparison
on forecast-selected dates. The new route selector cost both pilots reserve
finishes and increased floor exits relative to that control.

![Policy scorecard and distance earned per offered date](scorecard.png)

### Does more training help?

| Pilot | Primary finishes | With reserve | Floor exits | Timeouts | Deterioration finishes |
|---|---:|---:|---:|---:|---:|
| Autonomous | 22/42 | 15 | 20 | 0 | 5/42 |
| Cockpit | 19/42 | 14 | 23 | 0 | 8/42 |
| Recurrent 1× | 63/126 | 48 | 63 | 0 | 22/126 |
| Recurrent 4× | 51/126 | 39 | 75 | 0 | 17/126 |
| 4× + weakening | 52/126 | 37 | 74 | 0 | 18/126 |

The recurrent rows repeat the same 42 dates for three seeds. Each short
checkpoint finished 21 tasks. The standard longer runs finished 18, 15
and 18. The paired change was −9.5 percentage points (95% date interval
−18.3 to −0.8). The weakening runs finished 18, 20 and 14, a change of
−8.7 points (−18.3 to +1.6) versus short. More training reduced completion
in this setup. The experiment does not identify the cause.

On tasks that both the corresponding seed and autonomous finished,
the short checkpoints averaged +1.52 km/h, standard long −0.16 km/h
and weakening +1.19 km/h relative to autonomous, averaging seed-level
differences. Their shares of time circling across all starts were 20.3%,
18.5% and 18.2% versus 19.1% for autonomous. Less circling did not
translate into more completed tasks.

The [deterioration breakdown](breakdown.csv) separates consistently weak
from fading lift. In fading lift both packaged pilots finished just 1/21.
The short, long and weakening groups finished 2, 3 and 3 of 63 respectively.
An appropriate next test is to shorten the same fading tasks and separately
measure how many remain feasible for a pilot with more weather information.
These results alone cannot distinguish an impossible task from a poor decision.

![Matched tracks and altitude histories](flights.png)

Each column uses the date nearest the median predicted route index within
its condition. The normal column shows an isolated win for the weakening
recipe. The weaker case shows autonomous finishing below reserve and the
fading case shows all three hitting the floor. [Example identifiers](examples.json)
link the five-second samples to the original scored runs. The recurrent
representatives were chosen on validation.

### Does the planner help?

| Pilot | Strategy | Finishes | With reserve | Floor exits | Completed km |
|---|---|---:|---:|---:|---:|
| Autonomous | Fixed 60 km | 22 | 15 | 20 | 1,320 |
| Autonomous | Previous rule | 16 | 7 | 26 | 1,295 |
| Autonomous | Regional | 18 | 9 | 24 | 1,480 |
| Cockpit | Fixed 60 km | 19 | 14 | 23 | 1,140 |
| Cockpit | Previous rule | 17 | 12 | 25 | 1,290 |
| Cockpit | Regional | 14 | 10 | 28 | 1,140 |

All rows cover the same 42 starts, with zero timeouts. The regional planner
earned 12.1% more distance for autonomous than the fixed control but lost
six reserve finishes. For cockpit, distance was unchanged and four reserve
finishes were lost. It failed the [planner checks](planner-gates.csv).
The model learned from autonomous flights only. Evaluate separate
pilot-specific calibration before generalizing it to other policies.
See [all strategies](strategies.csv) for the recurrent representatives.

The [fixed-distance probability diagnostic](skill.csv) produced Brier scores
of 0.243 for the regional forecast, 0.243 for a separately refitted raw-index
control and 0.250 for a constant development forecast. The regional advantage
over raw was less than 0.001. It does not support a claim of better real-world
weather prediction.

## What the planner sees

[![Forecast viewer with a Florida task and alternative distances](preflight.png)](preflight.html)

Open the downloaded HTML file locally. Pick any of 60 sampled 2025 dates,
move the time slider from 17 to 23 UTC and compare different task lengths.
The arrow field is modeled wind at 925 hPa. The color scale shows relative
convective potential. The probabilities estimate the autonomous pilot's
performance at declaration time and stay fixed as the map changes hour.
The viewer works offline and does not contain the later weather grid,
simulated outcomes or true thermal positions.

The forecast is our own statistical soaring model on top of
[archived HRRR grids](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html).
It uses one 13 UTC run over a 120 × 120 km square in central Florida.
The nearest cell to the site is the center. Every second 3 km grid point
is retained, giving 21 × 21 samples at 6 km spacing. The local projection
uses the center's wind rotation across the region. We retained all 108
paired cycles and their [object hashes and availability proxies](inventory.json).
A timestamp on the archived object plus 60 seconds is the simulated receipt
time. We did not measure actual cockpit delivery.

The raw convective index is the cube root of positive boundary-layer depth
times positive surface heat flux, divided inside the root by 1,500 m ×
300 W/m². The learned correction combines that index, a 3 × 3 spatial
average and its time trend, hour, depth, cloud, heating and wind, with
ridge regularization toward the raw index. Its training target is the
same index calculated from a later 16 UTC model run for the same valid
hours. Both cycles come from the same numerical model. The exercise
measures forecast consistency, not observed vertical air motion.

### Forecast verification

| Input for 60 new dates | Mean absolute error | Root mean square error |
|---|---:|---:|
| Keep the 17 UTC snapshot all afternoon | 0.248 | 0.363 |
| Hourly raw convective index | 0.084 | 0.153 |
| Regional correction | 0.089 | 0.146 |

Hourly evolution clearly helps. The correction lowered squared error but
increased typical absolute error. Keep the hourly raw product as a control.
[Daily weather errors](weather-scores.csv) give each date equal weight.

### How distance is chosen

The [prior day screen](../season/protocol.md) fixes the launch decision,
start hour and deadline before sizing. It accepted 42 of 60 new dates.
The route shape is public and deterministic by date. All alternatives share
the same orientation, turnpoint count, starting state, weather seed, field
bounds and plume positions. The simulator drives the plumes from the hidden
16 UTC heating and depth grids. The strength pattern is assigned at initial
plume coordinates and advects with the field. Cells beyond the grid use the
nearest edge. Background wind and depth at launch still use the center cell.
The atmosphere retains the compact seasonal model and stochastic local errors.

The planner samples 41 points along each candidate at an assumed 38 km/h.
Two regularized logistic models use distance, mean and lower-tail potential,
the endpoint change, headwind, wind speed, launch depth and remaining time.
They estimate task completion and reserve conditional on completion. The
displayed reserve probability is the product. We fit these models to 140
[development flights](train.csv) by the frozen autonomous pilot over 35
dates in 2023. The second forecast cycle is used for historical training
targets and simulator physics only.

The candidate distances are 40, 60, 80 and 100 km within the assumed time
budget. The score credits completed km and subtracts 45 km per predicted
failure and 20 per low finish in expectation. These are experimental
weights. A day accepted by the original screen must receive a declaration
even when all scores are negative. The [frozen schedule](schedule.json)
chose 60 km eleven times, 80 km seventeen times and 100 km fourteen times.
The mean of 81.4 km is close to the prior rule's 82.3 km. Declines, floor
exits and timeouts earn zero credited distance. Reused declarations are
counted once per strategy without repeating identical flights.

## Recurrent training and evaluation

All new pilots adjust the packaged autonomous PPO motor at four-second
intervals. They receive the same existing cockpit channels, motor commands,
launch-hour forecast, declared distance and time budget. The regional map
is used in preflight planning. We did not add a hidden weather signal,
controller override or a new in-flight observation channel.

- **Recurrent 1×** is saved after 32,768 decisions on each standard training
  run. **Recurrent 4×** continues to 131,072 decisions or 524,288 nominal
  simulator seconds. Episode endings shorten a few actions.
- **4× + weakening** uses the same budget. Four starts in each randomized
  block of ten replace ordinary draws with two weakening and two decaying
  cases. The other six keep the original seasonal sampling, which may
  itself include these conditions. Every decision incurs an extra cost
  of 0.025 times the squared fraction of a 400 m shortfall below 550 m,
  capped at 0.025. This uses instrument altitude. Exposure and cost change
  together, so this study cannot isolate their individual contributions.
- The policies train in the prior seasonal simulator. The regional sky is
  an out-of-distribution evaluation. Validation uses seven 2024 launches
  to select a median seed by finishes, reserve and deadline cost. Six
  separate 2024 launches provide confirmation. The 2025 sample uses days
  4, 9, 14, 21 and 27 of every month, disjoint from the prior seasonal test.
  The primary comparison fixes distance to 60 km. A paired challenge
  alternates 35% weaker plumes with lift that starts fading at minute 10
  and reaches 20% of the unmodified value at minute 34. Legacy tests use
  24 fresh starts.
- A reserve finish requires the entire flight to stay at or above 300 m.
  Floor exits are simulator terminations. The bootstrap resamples 42 dates
  with paired policies after averaging the three seeds on each date.
  It does not account for training-seed uncertainty or multiple testing.

The [training log](training.json), [declarations](offers.csv),
[distance predictions](predictions.csv), [decision table](gates.csv),
[paired intervals](intervals.csv) and [manifest](manifest.json) accompany
the results. The [experiment log](../../experiments/EXPERIMENTS.md) records
seeds and execution details. Trained research weights and sampled trajectories
remain under ignored results.

**Simulator research only.** The index cannot resolve individual thermals
or certify weather, terrain clearance, route feasibility or landing options.
Neither the viewer nor these agents should be used for operational decisions.
