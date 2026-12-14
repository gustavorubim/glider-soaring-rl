# Horizon v2 · Which tasks can the pilots finish?

[Paired replay](replay.html) · [Preflight map](preflight.html) · [Fixed protocol](protocol.md) · [Per-seed results](paired.csv) · [Reproduce offline](../../experiments/README.md#horizon-v2-and-strategic-control)

## Promotion decision

**Keep Autonomous as the default and Cockpit as the packaged comparison.**
Strategic PPO is the strongest new candidate on the main panel. It needs
better results on different tasks before replacing either package.
Retain the feasibility test, checkpoint records and offline weather viewer
as research tools. Neither new policy passed the [promotion criteria](gates.csv).

![Task completion, reserve, validation curves and planning outcomes](scorecard.png)

### Fixed 60 km tasks

| Pilot | Finished | Rate | Kept 300 m | Floor exits | Timeouts | Paired speed change |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous | 40/82 | 48.8% | 25 | 42 | 0 | Reference |
| Cockpit | 35/82 | 42.7% | 26 | 47 | 0 | −3.13 km/h |
| Recurrent PPO 1× | 128/246 | 52.0% | 83 | 118 | 0 | +0.64 km/h |
| Recurrent PPO 4× | 121/246 | 49.2% | 77 | 125 | 0 | −1.40 km/h |
| Strategic PPO 4× | **138/246** | **56.1%** | **97** | 108 | 0 | **+1.04 km/h** |
| Privileged diagnostic | 44/82 | 53.7% | 28 | 38 | 0 | −1.00 km/h |

The three-seed rows fly the same 82 scenarios three times. Reserve counts
require finishing without falling below 300 m. Paired course speed uses
only flights that both pilots finished, averaging the differences for
each training seed. Strategic PPO finished 41, 48 and 49 tasks, keeping
reserve on 36, 32 and 29 respectively. It spent 17.8% of flight time
circling versus 18.5% for Autonomous. Its mean bank travel was slightly
higher at 11.27 versus 11.18 degrees per second.

The estimated strategic completion gain over Autonomous was 7.3 percentage
points. The [paired 95% interval](intervals.csv) ran from −2.4 to +17.5
points. The corresponding gain over Cockpit was 13.4 points (+1.6 to
+25.2). On confirmation, Strategic finished 1/6 with no reserve finishes.
Cockpit finished 2/6 and Autonomous kept reserve on its one finish. On
legacy tasks, Strategic finished 12/24 with 12 above reserve, behind
Autonomous and the 1× control at 15/24 with 13 above reserve.

### Did checkpoint selection help?

| Validation finishes out of 21 | ½× | 1× | 2× | 4× |
|---|---:|---:|---:|---:|
| Recurrent | 8 | 8 | 9 | 12 |
| Strategic | 9 | 9 | 9 | 13 |

[Selection](selection.json) chose the terminal checkpoint in both cases.
No intermediate checkpoint won. On the new test dates recurrent 4×
lost seven finishes and six reserve finishes against 1×, a completion
change of −2.8 points (−11.0 to +5.3). Its three seeds finished 46, 41
and 34 tasks versus 48, 36 and 44 at 1×. Retain 1× as the recurrent
control. The [validation trajectories](learning.csv) cover seven dates,
too few to establish a reliable stopping rule.

### How often is a finish possible?

**Another pilot without privileged inputs finished 34 of the 42 tasks
Autonomous missed.** Across all tested cockpit-only policies and seeds,
74 of 82 scenarios had at least one successful flight. Eight remain
unresolved. The union across pilots is a retrospective feasibility
check. No single pilot achieved that result.

The diagnostic pilot replaces the motor's noisy visual cues with a
simulator-derived map of thermal cores 90 seconds ahead at the current
altitude. It finished six scenarios both packaged pilots missed and
missed 14 that a packaged pilot finished. The motor still has to fly
the route. Never treat this diagnostic as an upper bound.

| Fading lift | 60 km finishes / 22 | With reserve | 40 km finishes / 22 | With reserve |
|---|---:|---:|---:|---:|
| Autonomous | 0 | 0 | 7 | 5 |
| Cockpit | 0 | 0 | 9 | 6 |
| Recurrent 1× | 0 | 0 | 8 | 6 |
| Recurrent 4× | 0 | 0 | 1 | 1 |
| Strategic | 1 | 1 | 8 | 6 |
| Privileged | 1 | 0 | 7 | 2 |

The same single fading scenario produced both 60 km finishes. At
40 km the number of [scenarios with a finish](feasibility.csv) rose
from one to 12. Every other attempt ended at the floor. This shows
that distance materially affects the stress test. It does not prove
the longer routes are impossible. See the [paired changes](shortening.csv).

[![Four synchronized examples with tracks and altitude](flights.png)](replay.html)

The [offline replay](replay.html) also includes both recurrent controls.
Use Play or drag the time slider. The [examples](examples.json) show a
privileged success against both packages on May 18, a Strategic versus
Autonomous disagreement on February 6, and the largest gain among the
four displayed pilots after shortening the task on April 6. Ties use
the first weather seed in sorted order. These are illustrative contrasts.

**Next experiment.** Test whether the strategic improvement transfers
with mixed legacy and regional training, keeping its budget and actions
fixed. Use a larger validation set spanning both types of task. Separately
test pilot-specific declarations with an explicit reserve constraint
under forecast uncertainty.

## Does more weather information improve preflight planning?

**Keep the fixed 60 km benchmark.** Horizon v2 changed only three of
41 accepted declarations. The effect depended on the pilot. Compared
with the fixed task, Cockpit earned more distance but kept the continuous
300 m reserve on four fewer flights. Autonomous lost both distance and
eight reserve finishes. V2 failed the [planner criteria](planner-gates.csv).

| Pilot | Declaration | Finished / 82 | With reserve | Floor exits | Timeouts | km per offer |
|---|---|---:|---:|---:|---:|---:|
| Autonomous | Fixed | 40 | 25 | 42 | 0 | 20.00 |
| Autonomous | Horizon v1 | 26 | 17 | 56 | 0 | 17.67 |
| Autonomous | Horizon v2 | 27 | 17 | 55 | 0 | 18.00 |
| Cockpit | Fixed | 35 | 26 | 47 | 0 | 17.50 |
| Cockpit | Horizon v1 | 32 | 21 | 50 | 0 | 21.67 |
| Cockpit | Horizon v2 | 32 | 22 | 50 | 0 | 21.67 |

Credit only the declared distance of a completed flight. Average both
draws, then all 60 dates including 19 declines with zero credit. Reuse
identical scored flights whenever the [declarations](offers.csv) agree.
Both planners used the same 140 earlier **autonomous** development
flights. Their scores need separate calibration for other pilots.
The V2 change bundles new weather inputs and an uncertainty discount.
The [flight results](planners.csv) cannot isolate their individual effects.

[![Offline Florida forecast viewer](preflight.png)](preflight.html)

Download and open the HTML locally to compare routes, map layers and
hours. The original screen decides whether and when to launch. The model
compares 40, 60, 80 and 100 km within the time window. V2 subtracts half
the validation error radius from the convective index before evaluating
the route. Neither planner selected 40 km on these launch dates.

### Forecast evaluation

| Inputs | Mean absolute error | RMSE | 80% band coverage | Dates beating v1 |
|---|---:|---:|---:|---:|
| Horizon v1 | 0.09079 | 0.14757 | 75.3% | — |
| Add solar geometry and terrain | 0.09098 | 0.14704 | 74.1% | 24/60 |
| Add cloud observations | 0.09112 | 0.14673 | 74.5% | 27/60 |
| Combine both in v2 | 0.09048 | 0.14614 | 74.0% | 26/60 |

V2 reduced average absolute error by 0.34%. The [paired 95% interval](forecast-skill.csv)
for v2 minus v1 was −0.00173 to +0.00102, including zero. The bands
undercovered. We calibrated hourly absolute errors on only seven dates.

The target is a **dimensionless proxy** based on boundary layer depth and
surface heat flux from a later model cycle. This measures agreement
between forecasts. There is no measured thermal-strength ground truth
here. The simulator generates individual thermals, winds and observations.
These results cannot estimate actual off-field landing probabilities.

- The [archive inventory](inventory.json) records timestamps and source hashes.
  The early 13 UTC [HRRR grid](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html)
  covers 120 km around Seminole Lake, Florida at 6 km spacing for 17–23 UTC.
  The 16 UTC cycle supplies labels and hidden simulator conditions only.
- Use the latest eligible 16:30–16:49 UTC GOES-East cloud mask subject to
  the 17 UTC cutoff, switching archives at the [2025 handover](https://www.ospo.noaa.gov/data/messages/2025/04/MSG_20250407_1510.html).
  At least three of nine nearby samples must pass quality checks. Missing
  pixels revert to the forecast, including all of March 13, 2025. The local
  cloud anomaly decays with a two-hour time constant.
- Coarse terrain height and local relief are statistical inputs only.
  Missing historical shortwave tiles motivated a consistent approximation
  using solar angle and cloud cover. This is neither measured irradiance
  nor a terrain clearance model.

## How to read the benchmark

The [schedule](schedule.json) uses 35 development launches in 2023,
seven validation launches and six confirmation launches in 2024, and
60 new offered dates in 2025. Sample the 6th, 13th, 18th, 23rd and 28th
of each month. Two draws per accepted date give 82 primary scenarios.
Weather, course shape and launch time are paired across pilots. Draws and
training seeds are averaged within each date before 10,000 paired date
resamples. The intervals describe date variation for these trained seeds.

Both methods keep the 1 Hz autonomous PPO motor frozen. They see cockpit
observations, its two commands, and the same seven launch context values
for wind, depth, cloud cover, heat, task length and time available. Horizon
v2 affects preflight task selection only. The policies never receive
the privileged core map.

- Recurrent PPO adjusts bank and speed every four seconds.
- Strategic PPO chooses a heading offset of up to 0.32 radians, a cloud
  cue multiplier from 0.35 to 1.65 and a speed bias every 32 seconds.
  Heading offsets taper near turnpoints and are disabled before the
  start. Motor changes from heading and cloud cues take effect on the next
  one-second observation. Speed adjustments shrink in turns.
- Both use the prior seasonal training mixture of six regular, three
  challenge and one stress case per block of ten. The [training records](training.json)
  give actual simulator seconds and update counts. A nominal 1× is
  131,072 simulator seconds. Equal nominal time gives strategic PPO fewer
  decisions and updates. The architecture and decision rate change together.

The fixed 1× and terminal 4× controls come from the same recurrent runs.
Use one budget per recipe selected across three seeds on validation.
Use all three seeds in primary evaluation and the median validation seed
on confirmation, fading and 24 historical-style regression tasks. Matching
checkpoints reuse the same audited rows. The fading test takes the first
accepted date each month with a launch, twice per date. Lift begins to
weaken after 10 minutes and reaches 20% of its usual strength at minute
34. This is a deliberate stress test.

The [experiment log](../../experiments/EXPERIMENTS.md) includes commands,
seeds and failed attempts. See the [file hashes](manifest.json) and stage
locks for scoring inputs. Raw telemetry and checkpoint ZIPs stay in
ignored working storage. The offline replay embeds the selected samples.
