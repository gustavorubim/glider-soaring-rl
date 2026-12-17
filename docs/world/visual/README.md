# Can Core use a cloud forecast to pick a better route?

**Promote the lift predictor as the preferred simulated camera profile. Keep Core as the default.**
The predictor reached **70.12%** on the independent primary score, compared with **68.68%**
for corrected Core and **69.45%** for the fixed camera. Paired gains were **+1.45 percentage points**
over Core (95% interval +0.93 to +1.98) and **+0.68** over the fixed camera (+0.18 to +1.18).
All five seeds improved against both. Differences use unrounded scores.

The [locked rule](design.md) passed on completion. Compared with the previous camera rule, the
predictor also gained 0.57 km/h and saved 51 seconds of circling on common normal finishes.
Keep the instrument correction. Decline promotion for direct visual PPO at this budget.

Run the [packaged seed 4](../../../models/world/README.md) with
`python experiments/world_pilot.py --pilot predict`. The additional [14 KB network](../../../models/world/visual-predictor.pt)
estimates lift ahead. Core continues to choose flight mode, speed and circling behaviour.
The camera and atmosphere are simulated. These results support simulator research only.

[Paired replays and route plots](#what-changed-in-flight) · [Methods](reproduction.md) · [Evidence](#evidence)

## Independent results

The two main panels give equal weight to normal air and 1.6× gust amplitude. Each pilot flew
4,096 identical starts with each of five training seeds in each setting. This gives 40,960
paired comparisons against Core for the primary score. The predictor turned 2,068 failures
into finishes and lost 1,475 previously successful flights, for a net **593 additional finishes**.
Each seed improved, by 1.17 to 1.72 points. Repeated weather days and tasks introduce correlation.
The paired 95% intervals resample region-days and training seeds.

![Selection and independent results](comparison.png)

| Setting | Core | Lift forecast | Finish change in points, 95% interval | Paired speed Δ (km/h) | Paired circling Δ (min) |
|---|---:|---:|---:|---:|---:|
| Normal | 71.16% | 72.28% | +1.12 (+0.49 to +1.84) | +0.81 | −1.19 |
| 1.6× gusts | 66.19% | 67.97% | +1.78 (+0.99 to +2.52) | +0.73 | −1.12 |
| Stress | 26.92% | 29.51% | +2.59 (+1.63 to +3.56) | +0.77 | −1.09 |
| Large-eddy | 49.14% | 49.14% | 0.00 | 0.00 | 0.00 |

On 13,910 shared normal finishes the predictor gained 0.81 km/h (+0.57 to +1.06) and spent
71 seconds less circling (51 to 93 seconds). Stress includes 2.5× gusts and other perturbations.
The recorded large-eddy flows have no camera images. All five pairs of outcome files were
byte-identical, verifying the fallback to Core. This comparison cannot establish visual
performance in those skies.

Each cell below gives Core → lift forecast as a percentage of starts. Reserve requires at least
300 m throughout the completed task. Field outcomes classify what is within reach at the 200 m
cutoff. The simulator does not fly a landing.

| Setting | Reserve | Near field | Missed field | Timeout |
|---|---:|---:|---:|---:|
| Normal | 65.00 → 66.32 | 28.06 → 26.91 | 0.679 → 0.688 | 0.103 → 0.122 |
| 1.6× gusts | 59.42 → 61.49 | 32.84 → 31.07 | 0.884 → 0.840 | 0.088 → 0.117 |
| Stress | 22.26 → 24.75 | 67.43 → 64.84 | 5.596 → 5.571 | 0.059 → 0.083 |
| Large-eddy | 43.37 → 43.37 | 49.37 → 49.37 | 0.913 → 0.913 | 0.581 → 0.581 |

Reserve finishes improved in both primary settings. Normal field misses increased by 0.01 points
(−0.21 to +0.21). The comparisons do not support a claim that the pilot consistently avoids field misses.

### Which conditions benefited?

Of 96 scheduled 2020 HRRR dates, 95 downloaded and 85 contributed starts. These dates were absent
from all five previous archives. The six sites were reused from the thermal study. The calendar is
now used up for independent confirmation.

| Launch forecast | Starts per seed | Normal Core → forecast | 1.6× Core → forecast | Main change (points) |
|---|---:|---:|---:|---:|
| Blue | 788 | 86.70 → 86.83 | 82.66 → 82.92 | +0.19 |
| Cumulus | 487 | 88.54 → 90.31 | 83.53 → 87.10 | +2.67 |
| Fading | 893 | 67.05 → 68.24 | 62.91 → 64.37 | +1.32 |
| High cloud | 453 | 80.57 → 81.63 | 76.60 → 77.35 | +0.91 |
| Streets | 227 | 69.25 → 71.81 | 63.08 → 67.05 | +3.26 |
| Weak | 506 | 54.70 → 55.26 | 47.87 → 49.84 | +1.26 |
| Windy | 742 | 54.26 → 55.90 | 48.36 → 50.78 | +2.04 |

All seven group averages rose. The biggest observed differences were in cloud streets and cumulus,
with little change on blue days. These subgroups are descriptive. Streets had only 227 starts
per seed. Windy and weak days remain difficult.

The normal-air Core score dropped from 80.10% on validation to 71.16% on confirmation.
Windy starts rose from 285 to 742. Reweighting the validation scores to the new seven-group mix
gives 78.20%, so the group mix explains only part of the gap. Average task length actually
fell from 124.1 to 121.8 km. Different regions, weather within groups and dates also changed.

The descriptive preflight rule retained 1,854 starts. Core finished 85.75% of these in normal air,
the fixed camera 85.90% and the predictor 86.75%. On the 2,242 excluded starts the corresponding
rates were 59.10%, 59.61% and 60.31%. The primary comparison includes all starts.

Across the study, 204,800 validation flights and 204,800 confirmation flights were newly scored.
The physical comparison additionally reads 81,920 earlier validation outcomes. Replays and
training trajectories are separate.

## What changed in flight?

![Tracks and heights for Core, visual PPO and the lift forecast](demo/paths.png)

These two deliberately contrasting examples use the released Core seed and 1.6× gusts. Selection used
256 separate demonstration starts. Within each direction of disagreement, the nearest task to
125 km with verified standalone outcomes was chosen. Three candidates changed outcome when
flown alone and were skipped. The [manifest](demo/cases.json) records their IDs and the six
verified outcomes. The plots use the home airfield as origin. The first recorded point is tow release.

**Georgia, weak forecast, 109 km in an LS4.** Core reached the field cutoff 12 minutes in, after
8.4 km of progress. The predictor finished in 119 minutes, remaining at least 432 m above ground.
Visual PPO also finished but dipped to 263 m.

![Core and the predictive pilot in Georgia](demo/gain.gif)

**Illinois, blue forecast, 131 km in an ASG 29-18.** Core finished with a 296 m minimum, just below
the reserve. The predictor reached the field cutoff at 117.5 km of progress. Visual PPO reached
it at 78.0 km. A blue launch forecast is compatible with later simulated detections.

![Core and the predictive pilot in Illinois](demo/loss.gif)

The left side is Core. The right side is Core with the lift forecast. Both use a common elapsed clock
and stop at the end of their own flight. Green lift is visible only to the viewer. The map in gold is
Core's existing estimated lift map. The instrument display does not show the synthetic camera image.

## 1. The instrument correction

The previous variometer reacted to changes in eastward gust velocity. An identical 1 m/s headwind
step at 30 m/s gave a 0.765 m/s transient flying east, 0.382 northeast and zero north with one-second
lag. The [new calculation](../../../soaring_rl/world/flight.py) projects both horizontal changes
onto the heading halfway through the step. Response is now 0.765 m/s in every direction.
Tests cover both signs, three lags, pure crosswind, constant gust and a turning aircraft.

![Before and after the direction correction](instrument.png)

On the same 2025 validation starts, corrected Core finished **0.50 percentage points fewer**
tasks (95% interval −1.08 to +0.03). All five seeds moved down. Normal completion fell 0.25
points, compared with 0.75 at 1.6× gusts. Fixed-camera completion fell 0.59 points overall
(−1.04 to −0.17). Keep the correction on physical consistency grounds. It eliminates a
directional artifact without recalibrating gust magnitude or instrument lag. The aircraft
energy equations and the pilot's observation width are unchanged. Earlier recorded scores
remain tied to their original simulator.

## 2. Predicting lift at arrival

Core supplies the initial plan. On eligible cruise decisions with visible detections, the
predictor compares seven ground tracks out to 4 km. Each track is sampled at eight estimated
arrival times, using cockpit wind and airspeed. A small network estimates lift and the chance of
exceeding 1 m/s. A fixed rule balances predicted benefit against detour and deviation from Core.
When the frame is blank the planner leaves Core alone.

Across five streams the study collected 81,461 eligible cruise snapshots, reserving 18,155 for
diagnostics by training date. Every fit was paired with a second network trained on the same
examples with nine optical features zeroed. The table averages the five evaluations equally.
Lower errors are better.

| Held-out diagnostic | Without optical features | With optical features |
|---|---:|---:|
| Lift error, RMSE (m/s) | 1.236 | 1.227 |
| Probability error, Brier score | 0.1249 | 0.1235 |
| Mean predicted chance of lift above 1 m/s | 15.10% | 15.12% |
| Observed frequency | 15.00% | 15.00% |
| Mean simulated lift on the track ranked first (m/s) | +0.010 | +0.104 |

The strongest effect was in **which track ranked first**. All five visual models picked a
track with more lift on average than their blind counterparts. The pointwise error reduction
was small. Mean probability agreement alone cannot establish calibration across the full
range of predictions. Both models only see situations where the camera had detections.

The future labels are approximations. They sample the simulator at a nominal descent rate and
estimated arrival time. The detector is synthetic and derives cloud appearance from the same
simulator that evolves the thermals. These results cannot establish the value of a real camera.

## 3. Learning from the camera directly

Each of the five trained Core policies continued for 2,097,152 decisions with 30 new optical inputs.
Five control policies received the same PPO budget with those inputs zeroed. This tests adding
information to existing Core weights. The two continuations together used 20,971,520 decisions.

On the primary score, visual PPO gained **0.14 points against equal-budget masked PPO**
(−0.43 to +0.72). It lost 0.53 points of normal reserve and 0.68 km/h against the fixed camera,
missing both limits. It learned no clear advantage at this budget. The contrast with the predictor
suggests testing an auxiliary task that teaches the actor to rank tracks using future lift labels.

## Choosing one candidate

All five approaches flew 4,096 matched validation starts per seed in normal air and again at 1.6×
gusts. The main score averages the two completion rates. Speed and circling changes are paired
within each seed on common normal-air finishes. All changes below use corrected Core as the baseline.

| Pilot | Normal finish | 1.6× finish | Main change in points, 95% interval | Speed Δ (km/h) | Circling Δ (min) |
|---|---:|---:|---:|---:|---:|
| Core | 80.10% | 76.07% | — | — | — |
| Fixed camera | 80.46% | 76.89% | +0.59 (+0.15 to +1.00) | +0.26 | −0.40 |
| Masked PPO | 80.23% | 76.72% | +0.39 (−0.11 to +0.88) | −0.58 | +0.97 |
| Visual PPO | 80.44% | 76.79% | +0.53 (−0.14 to +1.21) | −0.42 | +0.64 |
| **Lift forecast** | **81.16%** | **77.75%** | **+1.37 (+0.80 to +2.03)** | **+0.82** | **−1.18** |

The predictor gained 0.78 points over the fixed camera (+0.29 to +1.33) on validation. It
cleared every eligibility limit. We froze the source, weather, models and selection report
before scoring one challenger on the independent dates. Visual PPO received no independent run.

## Next test

Vary how reliably the visible clouds correspond to usable lift. Introduce cloud shadows without
lift, aging clouds, hidden climbs and longer outages. Keep the frozen predictor and Core on the
same skies. Measure the detection quality at which steering stops helping. For a learned alternative,
use the predictor's track ranking as an auxiliary training target and repeat the matched PPO control.

## Evidence

* [Design and decision rule](design.md) · [Reproduction and assumptions](reproduction.md) · [Experiment log](../../../experiments/EXPERIMENTS.md)
* [Instrument comparison](physics.json) · [Forecast diagnostics](prediction.json) · [Weather calendar](weather.json)
* [Validation](val.json) · [Seed scores](val-scores.csv) · [Conditions](val-conditions.csv) · [Selection lock](freeze.json)
* [Confirmation](visual.json) · [Seed scores](visual-scores.csv) · [Conditions](visual-conditions.csv) · [Replay receipts](demo/cases.json)
