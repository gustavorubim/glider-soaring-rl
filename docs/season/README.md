# Choosing days and distances for simulated Florida flights

**Keep the day screen as a research benchmark. Rework the distance rule.**
The same two pilots flew a fixed 60 km task on all 60 sampled 2025 dates,
then flew separate forecast-sized tasks on the 35 dates the planner accepted.
The date screen separated easier and harder days in this simulator. On the
accepted dates the longer declarations cost each pilot six finishes and
reduced completed distance. No packaged weights or flight controls changed.

## What the planner contributed

| Same 2025 dates | Autonomous finishes | Cockpit finishes | Autonomous km | Cockpit km |
|---|---:|---:|---:|---:|
| Fixed 60 km on all dates | 23/60 | 23/60 | 1,380 | 1,380 |
| Fixed 60 km on declined dates only | 2/25 | 4/25 | 120 | 240 |
| Fixed 60 km on accepted dates only | 21/35 | 19/35 | 1,260 | 1,140 |
| Forecast-sized on accepted dates | 15/35 | 13/35 | 1,190 | 1,105 |

The [fixed task](fixed.csv) is an exploratory control added after the
[protocol](protocol.md). Each date uses the same seed and turnpoint count,
an 18 UTC start and a 21 UTC deadline. The [primary panel](test.csv) varies
time, deadline and distance together. It cannot isolate the effect of
distance alone. The simulated weather is generated from the same forecasts
used to choose the dates. The separation measures consistency within this
model, without independent evidence about real flyability.

Of 60 eligible offers, 35 launched (58.3%). Those routes averaged 83.4 km
and ranged from 35 to 120 km. The two reference pilots earned 19.83 and
18.42 completed kilometres per *offered date*, respectively. Each decline,
floor exit and timeout earns zero. Always report coverage alongside
completion and [distance](screening.csv). The planner did not get credit
for correctly declining a date, and the pilots never chose whether to start.

## Pilot comparison

**Keep autonomous as the default and cockpit as the opt-in comparison.**
No new training recipe passed every [advancement check](gates.csv).
Recurrent PPO came closest. Its representative matched cockpit on
confirmation (5 finishes, 3 with reserve in 6 starts), then led the
challenge panel (16 finishes, 11 with reserve in 35 starts, tied for
most finishes). It reached 15 legacy finishes in 24 starts, but only
12 with reserve against cockpit's 13. This small difference warrants
replication before any change to the baseline.

| Pilot or training recipe | Finishes | 300 m reserve | Floor exits | Timeouts | km per offer |
|---|---:|---:|---:|---:|---:|
| Autonomous PPO | 15/35 | 10 | 20 | 0 | 19.83 |
| Cockpit SAC | 13/35 | 9 | 22 | 0 | 18.42 |
| SAC with balanced replay and recovery | 61/105 | 41 | 44 | 0 | 28.36 |
| Recurrent PPO adjustment | 57/105 | 38 | 48 | 0 | 26.08 |
| Direct PPO | 6/105 | 3 | 99 | 0 | 2.47 |
| Direct SAC | 0/105 | 0 | 105 | 0 | 0.00 |

Every row uses the same 35 dates. The 105 starts repeat those dates for
three training seeds. The strongest primary result, SAC with both changes,
finished 17, 23 and 21 tasks across seeds. Its average gain over autonomous
was 15.2 percentage points (paired 95% interval −1.0 to +31.4 points).
It was 1.45 km/h slower on shared finishes, averaging the three paired speed
deltas. The median validation seed finished 1/6 on confirmation, versus 5/6
for cockpit. Treat it as a promising experiment. The direct policies learned
very little in this budget. Comparing them with pretrained pilots does not
resolve which algorithm would win with enough training.

The main weakness was altitude loss. Every primary failure hit the
simulator floor. Both references and recurrent PPO went 0/6 when the
lift decayed and 1/6 when lift was weaker. Even the best primary recipe
finished only 1/6 in decaying lift. On the extreme panel neither reference
finished any of 18. Use those cases to find failures, separately from
the forecast-selected tasks.

For the next experiment, hold start time, turnpoint count, deadline and
weather seed constant while varying declared distance. Fit a more
conservative sizing rule on development dates, then use untouched dates
to compare total credited distance, coverage, reserve and floor exits.
Retest recurrent PPO across more starts in weakening conditions.

![Scheduled tasks and separate robustness checks](scorecard.png)

[Scores by seed](paired.csv) · [Means](means.csv) · [Paired intervals](paired-intervals.csv) · [Advancement checks](gates.csv)

![Matched paths and height profiles for both packaged pilots](flights.png)

Each column shows the task nearest the median distance in one outcome group
(both finish, cockpit only, autonomous only, neither). Ties use date order.
[Example IDs](examples.json) identify the five-second samples from the scored
trajectories. There were eight shared finishes, seven autonomous-only and
five cockpit-only. The remaining 15 were failures for both pilots.
The green finish area is the simulator's 3 km radius cylinder. Turnpoints
use 500 m cylinders. See the same selection rule applied separately to
[balanced replay with recovery](flights-both.png) and
[recurrent PPO](flights-lstm.png) using their validation representatives.

## Forecast probabilities and alternate objectives

A regularized logistic regression for each packaged pilot used launch-hour
depth, heat, wind magnitude, cloud cover and declared distance. Only seven
2024 calibration starts were available. On the 35 held-out 2025 launches
the [Brier scores](probabilities.csv) were 0.259 versus 0.261 for a smoothed
constant with autonomous, and 0.242 versus 0.256 with cockpit. Lower is
better. Mean predictions of 56.7% and 22.7% missed the corresponding 42.9%
and 37.1% outcomes. Keep these exploratory estimates out of the launch rule.

In the [diversion diagnostic](options-summary.csv) a separate rule replaces
the task below 500 m after five minutes once the course has started. It can
choose home or the closest virtual destination among home, waypoints and
leg midpoints. Home-only produced 21 autonomous and 16 cockpit diversions
that reached the new target. The nearest policy reached 26 and 27. Only
6 and 4 flights respectively finished the original task under either rule.
Reaching a virtual 500 m cylinder is a navigation result. This diagnostic
does not change the primary policy or establish a landable destination.

## How to read the study

- **Primary** uses the one task declared from each accepted forecast. Both
  packaged pilots and all 30 new checkpoints fly the same starts. A finish
  means physically reaching the ordered objectives before the deadline.
  A reserve finish additionally requires at least 300 m throughout the
  flight. A simulator floor exit does not represent a recorded off-field
  landing. Cruise comparisons use only tasks both pilots finished.
- **Challenge** uses 35 paired flights per representative, rotating weaker
  lift, no cloud cues, additional wind, decaying lift, a low start and
  instrument dropout. **Stress** uses 18, rotating narrow cores, high wind,
  sparse lift and zero plume heating. **Legacy** uses 24 fresh starts on the
  two previous synthetic generators. Keep these [challenge](challenge-breakdown.csv),
  [stress](stress-breakdown.csv) and [legacy](regression-breakdown.csv)
  checks separate. The per-condition samples are small.
- **Training** uses 35 launchable 2023 dates. Each shuffled block of ten
  starts contains six primary, three challenge and one stress case.
  [Training records](training.json) show actual exposures, episode counts
  and hashes. Each run gets 131,072 nominal simulator seconds. Early episode
  endings can truncate multi-second actions. Eight methods learn adjustments
  to the frozen PPO motor using cockpit features and forecast context.
  The manager updates every 32 seconds, other adjustments every four.
  Balanced replay samples rare events more often. Recovery adds low-start
  drills. Both combines those two changes. Direct PPO and SAC instead learn
  full controls at 1 Hz from scratch. This short budget does not equalize
  prior training, decision counts or optimizer updates.
- **Selection** freezes terminal checkpoints. The median seed by validation
  finishes, reserve and deadline cost represents a recipe on confirmation,
  challenge, stress and legacy. All seeds count on the primary panel.
  Bootstrap intervals resample 35 dates after averaging seeds within each
  date. They omit training uncertainty and multiple-comparison corrections.
  A genuine advance requires more primary finishes and reserve finishes
  than both references and no decline on either measure on confirmation,
  challenge or legacy. Stress remains diagnostic.
- **Flight quality** includes time below reserve, bank movement per second,
  speed changes and paired cruise deltas. The extra turn analysis uses
  runs of at least 20 seconds above 20° absolute bank. Flat time measures
  the share spent in such runs with nonpositive net energy gain.
  Centering compares local positive lift with the best of that point and
  eight samples 200 m away during banked flight every ten seconds when the
  best exceeds 1 m/s. These hidden measurements are for evaluation only.

## Weather and limits

The [HRRR archive](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html)
provided forecasts at one Florida grid point near 28.41° N, 81.84° W.
The [inventory](inventory.json) accounts for 180 requested dates, five per
month over three years. The availability check excluded 18 before planning.
The remaining [forecasts](weather.csv) supply 17–23 UTC wind, boundary layer
depth, cloud cover and heat flux from the 13 UTC cycle. The timestamp proxy
does not establish the actual time a pilot could retrieve a forecast.
Use the effective splits in [offers.csv](offers.csv). The 2024 rows marked
train in the raw weather file are reserved for probability calibration only.

| Split | Available | Launches |
|---|---:|---:|
| 2023 policy training | 57 | 35 |
| 2024 probability calibration | 18 | 7 |
| 2024 validation | 17 | 7 |
| 2024 confirmation | 10 | 6 |
| 2025 test | 60 | 35 |

For [thermal calibration](calibration.csv), simulated tracks were compared
against aggregate [historical tracks](../realism/observed.csv). Compact
won on seven development dates with mean discrepancy 1.924 versus 2.271
for stationary. It lost on the separate validation date (1.943 versus
1.676) and two test dates (2.641 versus 2.227). This comparison changes
multiple parameters at once. The stationary sensitivity on the 35 planned
tasks produced 9 autonomous and 15 cockpit finishes, reversing the ordering.
Treat the thermal model and the pilot ranking as experimental.

These are simulated flights in perturbed forecast-derived conditions.
A single grid cell, synthetic thermal structure and simulated instruments
cannot reproduce the atmosphere along a route. No actual landing sites,
terrain, traffic, precipitation or airspace were validated. None of the
results estimates a real pilot's landout rate or supplies operational advice.

## Reproduction

Follow the [isolated workflow](../../experiments/README.md#seasonal-forecast-benchmark).
The archived weather inputs avoid network access. The [manifest](manifest.json)
covers results, figures and seasonal source files. Raw checkpoints and paths
stay under ignored results. The [experiment log](../../experiments/EXPERIMENTS.md)
records commands, seed ranges and unsuccessful comparisons.
