# Should the pilot decline a detour?

**Keep Core as the camera-free default and Predictive as the optional camera pilot.**
Three additions beat Core on the primary score. None showed a clear improvement over
Predictive. Risk, the candidate selected on validation, won two of five training seeds
against Predictive. Confidence had the highest independent mean and the best reserve
rate. Its +0.17 point lead over Predictive is consistent with a small loss or a small gain.

![Paired completion differences from both incumbent pilots](comparison.png)

## How much did the decision change?

Each option changes one part of Predictive's cruise decisions. The underlying RL policy,
lift predictor, thermal centring, instrument errors and steering gain stay fixed. Train
the additions on the same simulated examples so the comparison tests how they use
the available information. No pilot gets a cloud reliability flag.

| Pilot | Standard camera | Mixed errors | Primary | Difference vs Core | Difference vs Predictive | Seeds beating Predictive |
|---|---:|---:|---:|---:|---:|---:|
| Core | 77.25% | 77.25% | 77.25% | — | — | — |
| Predictive | 78.66% | 77.30% | 77.98% | +0.73 [+0.24, +1.20] | — | — |
| Confidence | **78.86%** | **77.44%** | **78.15%** | +0.90 [+0.48, +1.33] | +0.17 [−0.19, +0.50] | 4/5 |
| Online | 78.43% | 77.39% | 77.91% | +0.66 [+0.16, +1.15] | −0.07 [−0.36, +0.21] | 3/5 |
| Risk | 78.61% | 77.17% | 77.89% | +0.64 [+0.19, +1.12] | −0.09 [−0.51, +0.30] | 2/5 |

Each camera column averages normal and 1.6× gusts. The primary score averages all four
settings equally. Differences are percentage points with paired 95% intervals from
4,000 resamples of region-days and training seeds. The same 4,096 tasks recur across
settings and seeds. The archive covers 96 unused 2019 dates across six regions. The
simulator sampled 79 of them. The geographical regions and year were used before.

* **Confidence** learned to accept or decline a proposed turn. On its independent primary
  trajectories it declined 794,293 of 3,979,442 proposed changes (20%). It finished 2,906
  paired flights that Predictive missed and missed 2,768 that Predictive finished. The
  resulting 138 additional completions in 81,920 pairs are a useful lead for replication.
* **Online** adjusted forecast strength from 4,477,453 matches between past forecasts and
  later GPS and netto readings. It changed 2.59 million heading commands by over 0.001 rad
  compared with the proposal at the same position. It lost 59 net finishes against Predictive.
  A pilot can only verify forecasts along its own track. The comparison does not isolate
  how much of the result comes from the initial prior versus later updates.
* **Risk** predicted the lower 20th percentile of mean air motion on each 4 km track,
  accounting for altitude and projected field access. It changed 1.45 million commands
  by over 0.001 rad. It gained 3,032 finishes and lost 3,106 against Predictive.
  Its five paired differences in seed order 4, 1, 2, 3, 5 were −0.165, −0.220, +0.372,
  −0.665 and +0.226 points.

### Why no promotion?

We fixed the [selection rule](design.md) before training. Validation used 2025 days.
All three passed the validation limits on completion, reserve, speed and missed fields.
Risk narrowly led validation at 78.875%, followed by Confidence at 78.867%, Predictive at
78.857%, Online at 78.712% and Core at 78.088%. We locked Risk before the independent test.
Risk passed the additional limits but missed both the positive lower bound and four-seed
requirement against Predictive. Confidence's interval against Predictive also crossed zero.
We made no substitution and shipped no new weights.

The same pattern appeared in the [prior camera study](../routes/README.md). With standard
observations every camera pilot improved completion over Core. With combined 60-second
extra lag, misplaced and missing observations, and intermittent outages, every interval
against Core included zero. These camera errors are simulated. Their real frequency is unknown.

## Training checks

Five runs generated 247,819 cruise snapshots on 2023–24 weather. We reserved 54,278
snapshots by date for diagnostics. Those dates are within the parents' training climate.
Confidence accepted 29,120 of 35,108 proposed changes on the withheld data. Immediate
counterfactual utility fell from 0.144 to 0.140 per proposal, averaged equally across seeds.
Risk's lower-tail forecast had 20.05% of outcomes below it on average. Aggregate quantile
coverage alone cannot show that the model chooses the better of two tracks.
Online's fitted prior slopes ranged from 0.67 to 0.93. The 1 km prior forecast had a mean
root-mean-square error of 1.17 m/s. See [training diagnostics](training.json).

## What changed in flight?

![Routes and height profiles for the five pilots](demo/paths.png)

* **[Weak lift in Texas, 48 km](demo/gain.gif)**. Risk and Core finished in 46:20.
  Confidence and Online took four seconds longer. Their lines overlap on much of the
  plot. Predictive reached the field cutoff after 37.8 km. Risk recovered from 235 m,
  so its finish did not meet the continuous 300 m reserve criterion.
* **[Georgia cloud streets, 177 km](demo/loss.gif)**. Risk reached the cutoff after
  143.5 km. The other four finished above the reserve throughout. Confidence was first
  in 2:40:53, followed by Predictive in 2:45:09.

The animations show Predictive on the left and Risk on the right. The green lift layer is
for the viewer only. We selected opposite outcomes in mixed errors and 1.6× gusts near
125 km from a separate 256-start pool, using the seed 4 pilots. Seventeen candidate cases
lost the required contrast when run individually. All ten plotted trajectories agree with
their [standalone scores](demo/cases.json). These examples are outside the benchmark.

## Completion by setting

| Setting | Core | Predictive | Confidence | Online | Risk |
|---|---:|---:|---:|---:|---:|
| Standard, normal | 79.67% | 80.91% | 81.23% | 80.75% | 80.97% |
| Standard, 1.6× | 74.84% | 76.41% | 76.49% | 76.11% | 76.25% |
| Mixed, normal | 79.67% | 79.69% | 79.69% | 79.76% | 79.60% |
| Mixed, 1.6× | 74.84% | 74.92% | 75.20% | 75.02% | 74.74% |
| Displaced, normal | 79.67% | 79.84% | — | — | 79.60% |
| Mixed, stress | 29.40% | 29.45% | — | — | 29.49% |

Only the nominee and controls flew the two extra settings. Stress includes 2.5× gusts.
No-field outcomes in stress were 5.31% for Core, 5.24% for Predictive and 5.30% for Risk.
The simulator checks field availability at 200 m and does not simulate a real landing.

### Primary outcomes and flying style

| Pilot | Continuous reserve finish | Field at cutoff | No field | Timeout | Paired speed vs Core | Paired circling vs Core |
|---|---:|---:|---:|---:|---:|---:|
| Core | 70.41% | 22.19% | 0.53% | 0.03% | — | — |
| Predictive | 70.99% | 21.49% | 0.50% | 0.03% | +0.58 km/h | −0.90 min |
| Confidence | 71.18% | 21.35% | 0.47% | 0.04% | +0.58 km/h | −0.88 min |
| Online | 70.92% | 21.57% | 0.48% | 0.04% | +0.41 km/h | −0.62 min |
| Risk | 70.97% | 21.60% | 0.48% | 0.03% | +0.56 km/h | −0.88 min |

Rates cover the four primary settings. Reserve means a finish with at least 300 m above
ground throughout the flight. Speed and circling use common finishes in standard normal
air. Against Predictive on its own paired subset, Risk lost 0.02 km/h and circled
0.03 minutes longer. Each pair has its own common finishers.

### Completion by condition

Descriptive four-setting averages. The last two rows regroup the same starts under the
existing three-hour forecast screen.

| Condition | Starts | Core | Predictive | Confidence | Online | Risk |
|---|---:|---:|---:|---:|---:|---:|
| Blue | 978 | 87.04% | 87.16% | 87.40% | 87.25% | 87.13% |
| Cumulus | 412 | 84.56% | 86.47% | 87.10% | 86.27% | 86.59% |
| Fading | 901 | 73.80% | 74.51% | 74.42% | 74.32% | 74.12% |
| High cloud | 655 | 74.26% | 74.30% | 74.30% | 74.16% | 74.15% |
| Cloud streets | 223 | 84.30% | 85.52% | 85.65% | 85.70% | 86.32% |
| Weak | 599 | 68.53% | 69.72% | 69.82% | 69.39% | 69.38% |
| Windy | 328 | 65.49% | 66.80% | 67.36% | 67.15% | 67.06% |
| Pass preflight | 2,005 | 85.98% | 86.42% | 86.64% | 86.38% | 86.44% |
| Outside screen | 2,091 | 68.89% | 69.89% | 70.00% | 69.78% | 69.69% |

## Next experiment

Compare Confidence with a simple age threshold and a control that randomly declines the
same fraction of proposals. Use new dates and predeclare the comparison. That would tell
us whether the learned model identifies poor changes or simply benefits from making fewer
turns. Keep reporting weak and windy days, where the remaining completion gap is largest.

## Evidence

We flew 245,760 new validation and 471,040 independent simulations and verified 122,880
archived controls. Core flies once per gust level. Retire all dates in
`data/world/trust-2019.npz` from future independent comparisons.

[Methods and commands](reproduction.md) · [Weather](weather.json) · [Lock](freeze.json)

[Validation](val.json) · [Per-seed scores](val-scores.csv) · [Conditions](val-conditions.csv)

[Independent test and decision](trust.json) · [Per-seed scores](trust-scores.csv) · [Conditions](trust-conditions.csv)
