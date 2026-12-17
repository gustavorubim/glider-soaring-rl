# Does a simulated cloud camera improve Core?

**Promote the camera as an optional simulator profile. Keep Core as the default.** The camera uses
Core's existing weights. A fixed rule nudges its cruise heading toward cloud development seen through
a delayed, noisy detector with a 5 km range and 20-second updates. This study tests what those
observations could be worth. It does not establish how well a real camera would detect useful clouds.

Run the released Core seed with `python experiments/world_pilot.py --pilot camera` using the
[World setup](../../../models/world/README.md). The [paired replays](#paired-examples) show a win and a loss.

## Independent results

The main completion score rose from **79.08% to 79.60%**, a gain of **0.53 percentage points**
(95% interval +0.10 to +0.98, computed before rounding). All five Core seeds improved on that score,
by 0.26 to 0.87 points. The [decision rule](design.md) weights normal and 1.6× gusts equally.
The improvement came mostly in rougher air. In normal air alone the interval includes zero.

![Core and the simulated camera on independent days](confirmation.png)

| Setting | Core finish | Camera finish | Change in points, 95% interval | Paired speed Δ (km/h) | Paired circling Δ (min) |
|---|---:|---:|---:|---:|---:|
| Normal | 81.37% | 81.54% | +0.17 (−0.35 to +0.73) | +0.19 | −0.29 |
| 1.6× gusts | 76.78% | 77.67% | +0.88 (+0.09 to +1.66) | +0.17 | −0.23 |
| Stress including 2.5× gusts | 33.85% | 34.70% | +0.85 (+0.04 to +1.74) | +0.17 | −0.23 |
| Large-eddy, sensor unavailable | 59.42% | 59.42% | 0.00 | 0.00 | 0.00 |

In normal air the camera turned 733 failures into finishes and lost 698 finishes. At 1.6× the
corresponding counts were 1,036 and 855. On 15,967 common normal finishes the camera gained
0.19 km/h (+0.09 to +0.29) and saved 18 seconds of circling (9 to 27 seconds).
A small net effect can hide substantial changes on individual flights.

Each cell below gives Core → camera, as percentages of starts. Reserve requires a finish with at
least 300 m throughout. The field and miss columns describe the simulator's 200 m cutoff. They
cannot predict real landing outcomes.

| Setting | Reserve | Near field | Missed field | Timeout |
|---|---:|---:|---:|---:|
| Normal | 75.09 → 75.58 | 18.22 → 18.10 | 0.376 → 0.327 | 0.034 → 0.029 |
| 1.6× gusts | 69.70 → 70.74 | 22.67 → 21.85 | 0.518 → 0.464 | 0.034 → 0.020 |
| Stress | 28.38 → 29.17 | 61.52 → 60.64 | 4.600 → 4.624 | 0.024 → 0.029 |
| Large-eddy | 52.76 → 52.76 | 39.79 → 39.79 | 0.479 → 0.479 | 0.303 → 0.303 |

### Where did it help?

These normal-air groups are descriptive. Their gains varied between validation and confirmation.
The [complete breakdown](thermal-conditions.csv) includes reserve and field outcomes in every setting.

| Forecast | Starts per seed | Core | Camera |
|---|---:|---:|---:|
| Blue | 878 | 90.66% | 90.75% |
| Cumulus | 199 | 83.22% | 84.12% |
| Fading | 848 | 77.85% | 78.02% |
| High cloud | 757 | 84.02% | 84.12% |
| Streets | 318 | 84.03% | 84.15% |
| Weak | 732 | 73.77% | 73.61% |
| Windy | 364 | 73.63% | 74.45% |

The preflight rule selected 1,938 starts. Completion on those was 88.63% → 88.88%, compared
with 74.86% → 74.96% on excluded starts. Both groups count toward the published scores.

### What was independent?

We selected one candidate on 2025 validation days, locked its parameters, and compared it with
Core on disjoint 2021 HRRR dates in Wisconsin, North Dakota, South Dakota, Louisiana, Michigan
and Kentucky. Of 96 site-days, 79 contributed starts. Treat this [archive](weather.json) as used
for future studies. The large-eddy volumes were reused for sensitivity only.

The study scored 491,520 validation flights and 163,840 confirmation flights across five Core
training seeds, with 4,096 matched starts per seed, pilot and setting. These 655,360 simulations
reuse tasks and weather. The intervals resample training seeds and region-days together.
Only the finalist received an independent comparison. The other results below guide research.

## What we saw before choosing a finalist

All eight approaches flew the same 4,096 validation starts per seed in normal conditions and again at 1.6 times gust amplitude.
The main score gives those settings equal weight. Only the student and the extra PPO control received more reinforcement
learning. The other approaches test a change to a single component of each frozen Core pilot.

![Changes in task completion, cross-country speed and circling time](comparison.png)

| Arm | Normal | 1.6× | Main change, 95% interval (points) | Speed Δ (km/h) | Circling Δ (min) |
|---|---:|---:|---:|---:|---:|
| Core | 80.35% | 76.83% | — | — | — |
| Adaptive geometry | 80.41% | 76.78% | 0.00 (−0.55 to +0.55) | −0.04 | +0.07 |
| Departure | 79.63% | 75.79% | −0.88 (−1.45 to −0.31) | +1.02 | −1.41 |
| Student | 80.24% | 76.89% | −0.02 (−0.60 to +0.57) | −0.19 | +0.32 |
| Extra PPO | 80.46% | 77.19% | +0.23 (−0.42 to +0.83) | −0.36 | +0.72 |
| Camera, 5 km every 20 s | 80.86% | 77.67% | **+0.68 (+0.27 to +1.11)** | +0.32 | −0.45 |
| Camera, 2.5 km every 20 s | 80.55% | 77.55% | +0.46 (+0.04 to +0.92) | +0.31 | −0.42 |
| Camera, 5 km every 60 s | 80.54% | 76.92% | +0.14 (−0.24 to +0.54) | +0.17 | −0.23 |
| Forecast planner | 80.62% | 77.30% | +0.38 (−0.28 to +1.02) | +0.31 | −0.32 |

### 1. Adaptive thermal geometry

**Keep the current finder.** We collected 120,000 examples, 35,370 in large-eddy skies. The additional
network scored four radii and nine nearby centres using the old finder's embedding. Bank and position
corrections changed individual flights but did not improve average performance. One limitation is that
the embedding was originally trained for a single radius. Changes also compete with Core's own
centering corrections. A direct test of a finder trained end to end on net climb remains open.

### 2. Counterfactual departure

**Reject this departure policy.** We forked 33,600 established climbing states into six four-minute
continuations each. The faster policy lost 0.72 points of normal completion and 1.29 points of normal
reserve finishes. The extra speed would fail to compensate for either loss under the written rule.
The networks predicted differences between actions poorly. The mean R² against held-out training streams
was below zero for all five alternatives. Predicting four minutes of progress plus altitude may obscure
the downstream value of leaving with more reserve. A longer evaluation of uncertain choices is more
promising than forcing an earlier departure.

### 3. Teacher and student

**Keep the diagnostic labels.** The five students saw 67,200 examples in total before excluding each
student's own stream. They predicted about 32% of the variance in near-term altitude loss and 70% of
the variance in reaching the turnpoint or finish. The latter depends strongly on the distance remaining.
The relative value of waiting 30 seconds had mean R² −0.038. Each student and control received
1,048,576 additional PPO decisions. The student lost 0.26 points against that matched control
(95% interval −0.94 to +0.43). There is no evidence that adding these predictions improves the pilot.

### 4. Visual observations

The 5 km detector with 20-second updates ranked first. It passed on both primary settings, with
606 extra normal finishes and 501 losses across the five training seeds. Its gain in normal conditions
varied from +1.50 points on cloud streets to −0.46 in weak weather. The blue forecast group improved
0.73 points, whereas the cumulus forecast group lost 0.28 points. Forecast classes are assigned at
launch and do not determine what the simulated camera sees at every location or time.
Additional validation stress flights gained 0.27 points (−0.41 to +0.98).

The detector is a **simulation of a sensor**. A fixed rule steers toward promising visual observations.
It uses a delayed, noisy view generated from simulated cloud development. No real camera data were used.
The simulator links cloud formation to its model of thermal life cycles. This may overstate the
information a real image contains. No matched optical scene is available in the recorded large-eddy
flows. There the camera returns blank frames, so equality with Core is a fallback check only.

### 5. Atmospheric calibration

The simulated rows are averages of five block medians for a fixed conventional pilot. The two Florida
records use the same five-second track segmentation and represent different contest days. The comparison
tests the simulator and the measurement procedure together. It does not directly measure Core's behaviour.

| Source | Median climb (s) | Radius (m) | Climb (m/s) | Glide sink (m/s) | Circling variability (m/s) |
|---|---:|---:|---:|---:|---:|
| 2024 logs | 170 | 147 | 1.30 | 0.69 | 1.77 |
| 2026 logs | 200 | 136 | 1.07 | 0.79 | 1.66 |
| Normal simulation | 223 | 116 | 1.18 | 1.00 | 1.64 |
| 1.6× gusts | 225 | 119 | 1.15 | 1.01 | 2.01 |
| 2.5× gusts | 216 | 130 | 1.13 | 1.04 | 2.63 |

Variability here is the typical standard deviation of consecutive changes in vertical speed derived
from height. It is sensitive to altitude noise and the pilot's manoeuvres. **Keep the gust multiplier
unchanged.** None of the tested values simultaneously matched climb duration, glide sink and variability.
The existing archive lacks synchronized raw inertial, pitot and variometer readings.

A [controlled instrument test](probe.json) found a heading dependence. At 30 m/s, the same 1 m/s
along-track headwind change increased the first variometer sample by 0.765 m/s heading east and
0 m/s heading north with the one-second lag setting. The [current calculation](../../../soaring_rl/world/flight.py)
uses only the eastward gust change. The experiment kept that physics constant across all pilots.
Test a projection of both horizontal components and rotational invariance on a separate physics branch
before treating simulated gusts as representative of flight.

### 6. Route planning and feasibility

The forecast planner improved normal completion by 0.27 points (−0.43 to +0.99). Its speed gain
was 0.31 km/h. Two **ineligible diagnostics** show the value of better information under this simulator.
With the same Core pilot, a search using exact local lift reached 84.03% normal completion and gained
3.90 km/h. A two-leg search with future simulator lift reached 85.13% and gained 4.72 km/h. The latter
also searched farther ahead. The comparison does not isolate the value of prediction alone.

Of the 4,096 validation tasks, 455 defeated every Core seed. Forecast routing rescued 44 of those,
local privileged routing 62 and longer privileged routing 69. These sets overlap. **368 remained
unsolved** by every tested routing strategy. A stronger planner might solve them. Keep them in the
benchmark. The preflight filter selected 2,326 starts, with 86.89% Core completion against 71.76% on
the excluded starts. That difference describes the forecast mix, not an improvement to Core.

## Paired examples

The left side is Core. The right side adds the simulated camera. Both fly at 1.6 times normal gusts
and share an elapsed-time clock. Green lift is an aid for the viewer. Gold is the pilot's existing
lift estimate. Neither panel displays a real camera image.

These examples deliberately show opposing outcomes from 256 separate validation starts, closest to
125 km among verified pairs in each direction. One proposed example changed outcome in single-aircraft
inference and was skipped. [Scores and replay hashes](demo/cases.json) refer to the final standalone
flights. These illustrations did not affect selection.

**Cloud streets in Texas, 111 km, ASK-21.** The camera pilot completed the task with a minimum of
370 m. Core reached the field cutoff after 55 km of task progress.

![Texas cloud streets comparison](demo/gain.gif)

**Fading day in Texas, 72 km, LS4.** Core finished but went below 300 m. The camera pilot reached
the field cutoff after 63 km of progress.

![Texas fading day comparison](demo/loss.gif)

## Evidence

* [Validation scores](val-scores.csv), [conditions](val-conditions.csv) and [paired intervals and file receipts](val.json)
* [Independent scores](thermal-scores.csv), [conditions](thermal-conditions.csv) and [paired intervals and file receipts](thermal.json)
* [Training diagnostics](teacher.json), [calibration](calibration.json), [weather dates](weather.json) and [selection lock](freeze.json)
* [Design](design.md), [reproduction](reproduction.md) and [experiment log](../../../experiments/EXPERIMENTS.md)
