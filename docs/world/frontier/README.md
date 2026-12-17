# Can the pilot use a better lift forecast?

[Experiment design](design.md) · [Frozen inputs](freeze.json) · [Reproduction and metrics](reproduction.md) · [Earlier baseline](../robustness/README.md)

**Keep [wide.pt](../../../models/world/wide.pt) as the default pilot. Use
[no-map.pt](../../../models/world/no-map.pt) when the lift map or its imagery is not available.**
The no-map pilot passed the predefined decision rule and gained two points of
stress finishes. [Follow-up flights](#6-where-does-the-stress-gain-come-from) showed
that the gain comes from handling 2.5 times the normal turbulence. With normal
turbulence it finished no more tasks than its parent, and fewer than an equally
trained pilot that kept the map. That pilot, extra PPO, finished most often
outside the rough-air panels but is 1.3 km/h slower than the parent and missed the preset speed
limit. It needs new days before any promotion.

## What we trained

We continued all five frozen wider-trained parents in five ways, with
2,621,440 additional decisions per run. The 25 PPO runs totaled 65,536,000
decisions. Each training stream lasted 12,800 simulated seconds across one
or more episodes. The [previous study](../robustness/README.md) used 5,120.
We held the training mixture, architecture and decision cadence fixed across
arms. The shared field-diversion guard remained active.

The no-map arm masks the map group, including age and local lift, after input
normalization and skips the map estimator. It retains onboard instruments,
wind estimates, the polar, forecast, task, climb memory and field information.
It starts from a checkpoint previously trained with the map. It does not test
whether a pilot trained entirely from scratch needs a map.

## Screening on 2025 weather

Each row averages five pilots flying the same 4,096 tasks per setting on 65
region-days. Reserve requires a finish with continuous clearance of at least
300 m. Speed and circling changes use common normal finishes relative to the
corresponding wider-trained parent.

| Training | Normal finish | Normal reserve | Stress finish | Stress reserve | Speed Δ (km/h) | Circling Δ (min) |
|---|---:|---:|---:|---:|---:|---:|
| Wider parent | 78.48% | 73.15% | 24.84% | 20.52% | — | — |
| Extra PPO | 78.55% | 73.48% | 27.15% | 22.61% | −1.28 | +1.93 |
| No lift map | 78.14% | 73.46% | 26.87% | 22.71% | −0.97 | +2.20 |
| Probability map | 78.44% | 73.45% | 27.60% | 23.01% | −1.66 | +2.29 |
| Thermal reward | 78.45% | 73.37% | 26.53% | 22.03% | −0.99 | +1.40 |
| Both | 78.69% | 73.73% | 27.13% | 22.95% | −1.59 | +2.18 |

The no-map and thermal arms met the preset tolerances. No map ranked higher
on aggregate finish and reserve changes. It passed the 1 km/h normal speed
limit by only 0.03 km/h. The estimated speed change had a 95% interval of
−1.40 to −0.48 km/h. Treat this threshold as a design preference. A user
prioritizing pace or less circling would have reason to keep the parent.

![Paired changes in completion from each training recipe and the selected pilot](training.png)

## 1. Probability maps

We rebuilt 49,152 training frames from the corrected satellite feed, with a
15% large-eddy mixture and wider training skies. Starting from the existing
lift network, five fits learned the expected log-scaled usable lift and the
probability that cell-average usable climb meets 0.15 m/s, now and ten
minutes ahead. A small penalty for uncertain forecasts reduces the lift
estimate passed to the existing actor. Truth supplies training labels only.
The control converts the old map to probabilities with an empirical lookup
table fitted only on training data.

| Weather | Horizon | Brier score, old → new | Calibration error, old → new | Actual lift in top cells (m/s), old → new |
|---|---|---:|---:|---:|
| Validation | Now | 0.1691 → 0.1657 | 4.27% → 2.52% | 0.630 → 0.627 |
| Validation | +10 min | 0.1712 → 0.1680 | 4.33% → 2.81% | 0.593 → 0.591 |
| Confirmation | Now | 0.1797 → 0.1764 | 5.29% → 2.46% | 0.555 → 0.552 |
| Confirmation | +10 min | 0.1812 → 0.1770 | 5.54% → 2.69% | 0.529 → 0.526 |

The probabilities improved on both metrics, where lower is better. The
highest-ranked cells contained slightly less usable lift. The agent needs to
choose among reachable cells, so better calibration alone was insufficient.
The map added 0.45 stress completion points over extra PPO on validation
(95% interval −0.39 to +1.33). Its normal speed penalty ruled it out.
We did not run this arm as a new-region flight contender. The fresh-data
calibration check used separate conventional-pilot frames.

## 2. Thermal decisions

After 60 s in a circle, the thermal arm penalized staying in less than
0.25 m/s of indicated climb above 600 m, and leaving useful lift below
600 m with a negative glide margin. On ordinary validation flights the
parent stayed on 76.28% of qualifying weak-lift decisions, extra PPO on
78.13% and the thermal arm on 77.69%. These are averages of five seed-level
rates, conditional on reaching those states. The new reward barely shifted
the rate against extra PPO and lost 0.62 stress completion points.
The parent already chose to cruise on only 0.21% of the qualifying
low-altitude, useful-lift decisions. The opportunity to change that
specific action was small.

The previous 2022 stress comparison had 391 gains and 335 losses. A first
audit with the historical source matched only 253 of those 726 pairs. Repeating
the same script later matched all 4,096 flights of both pilots, and so did a separate
checkout of the old simulator. We do not know why the first attempt drifted. It ran
while training was using the same computer. The [historical audit](first-mode.csv) now covers every
pair. At the first mode difference the wider pilot entered or kept circling in 233
gains and 186 losses, and cruised in 147 gains and 138 losses. The other 22 pairs were
opposite turn directions or had no mode disagreement. Repeating the new designated parent
on the full validation stress panel also reproduced all 4,096 outcomes, durations
and minimum altitudes.

For the new seed 4 comparison, both pilots matched the recorded outcomes
and durations on all 4,096 validation stress tasks. The no-map pilot gained
415 finishes and lost 296. In 250 gains and 156 losses, it entered or
continued circling when the parent requested cruise at their first mode
difference. In 151 gains and 128 losses it requested cruise instead.
The other cases were opposite turn directions or had no mode disagreement.
The median time to that first difference was 120 s for gains and 110 s
for losses. Different continuous controls can move the aircraft apart
before the mode changes. This [mode audit](validation-modes.csv) describes
behavior without attributing the final outcome to a single action.

### Replay sensitivity

Changing the evaluation batch from 1,536 to 768 on those same tasks
flipped the finish outcome in 347 parent and 225 candidate flights.
The paired completion advantage was +2.91 and +3.05 points respectively.
This [batch check](batch.json) shows sensitivity at the trajectory level.
Use a fixed inference batch and log actions for comparisons of individual
flights.

### Two synchronized demonstration flights

The wider baseline is on the left. The right-hand pilot still sees the
forecast, instruments and its own climbs. Green lift is visible to the
viewer only. Both panels share a clock until a pilot ends its flight.
The examples are deliberately a gain and a loss from a separate pool of
128 validation seeds. Four potential gains changed direction when flown
individually and were excluded. Both GIFs match the independent one-flight
scores in the [case manifest](demo/cases.json). They have no role in selection.

**Florida, 223 km in an LS4.** The no-map pilot finished with a minimum
height of 311 m. The parent reached the cutoff after 193 km of task progress.

![Florida stress flight, baseline and no-map pilot on one clock](demo/gain.gif)

**Texas, 94 km in an LS8.** The parent finished with a minimum height of
677 m. The no-map pilot reached the cutoff after 76 km.

![Texas stress flight, baseline and no-map pilot on one clock](demo/loss.gif)

## 3. Which changes make the simulator difficult?

![Individual effects on finish and reserve rates](factors.png)

Starting from normal validation, reducing thermal radius by 11.3% cost
4.71 finish points. Reducing thermal strength by 9.5% cost 3.63 points,
adding 0.10 to the drag multiplier cost 3.42 and widening sensor errors
cost 3.13. Fixing delivery at its slowest supported delay (12 minutes
before scan quantization) cost 0.02 points. This comparison holds the
dropout process fixed.

The combined stress loss was 53.63 points. That prompted a separate,
exploratory turbulence test. Multiplying the gust amplitude by 2.5 cost
**22.73 points** in otherwise normal weather (95% interval −25.21 to
−20.34). Against the other stressors, the same roughness increase cost
**22.75 points** (−25.00 to −20.52). It affects both horizontal and
vertical gusts and therefore influences the variometer and centering.
The combined setting also changes thermal spacing, weather errors and
dropout. Individual effects cannot be added to explain it. No inference
about real-world turbulence prevalence follows from this sensitivity test.

## 4. Altitude error and field access

With drift of 12 m per hour standard deviation, an independent 8 m residual
ground reference lowered validation stress misses from 7.71% to 4.58%
(−3.13 points, 95% interval −4.08 to −2.23). A poorer, 25 m reference
gave 7.17%. Each synthetic flight drew one drift rate. The effective value
of the reference depends on this model.

We also continued copies of every aircraft that crossed the 200 m cutoff,
including those failing the old check. Success here only requires crossing
within 250 m of a synthetic field above 50 m AGL in 180 s. The continuation
uses the flight dynamics, varying wind and coarse simulated terrain. It
does not model a safe approach or touchdown.

| Validation, wider parents | At cutoff | Passed ranked distance | Reached ranked field | Reached nearest field |
|---|---:|---:|---:|---:|
| Normal | 4,401 | 4,307 | 4,401 | 4,401 |
| Stress | 15,391 | 13,874 | 15,352 | 15,343 |
| Stress, guard off | 15,179 | 8,509 | 15,016 | 14,968 |
| Stress with drift | 15,309 | 13,729 | 15,276 | 15,262 |
| Stress with drift and reference | 15,290 | 14,351 | 15,254 | 15,242 |

In stress, 1,487 of the 1,517 distance misses still reached the ranked field
in the continuation. Nine passing cases failed the continuation. Disabling
the guard gained 1.03 completion points but raised distance misses by 25.16
points and increased failed continuations from 39 to 163 across five seeds.
Keep the guard. A conservative distance score and a permissive point-arrival
test disagree too often to interpret either as a real landing rate.

## 5. Confirmation on new dates and regions

We locked the runs before opening the [2021 weather archive](weather.json).
We sampled 96 distinct dates in Nebraska, Mississippi, Indiana, Oklahoma,
Ohio and Arkansas. The original launch filter produced flights on 83
region-days. The six states and the year were outside the training set.
Each of the three recipes flew the same 4,096 starts per setting for
each of five seeds. Normal and stress share starts. They measure different
simulator settings. They are not estimates of how often pilots encounter
those conditions.

| Measure | Wider parent | Extra PPO | No map | No map minus parent, 95% interval |
|---|---:|---:|---:|---:|
| Normal finish | 80.46% | 81.15% | 80.70% | +0.24 points (−0.44 to +0.91) |
| Normal reserve finish | 74.36% | 75.17% | 74.99% | +0.63 (−0.10 to +1.40) |
| Stress finish | 26.37% | 27.99% | 28.37% | **+2.00 (+0.57 to +3.51)** |
| Stress reserve finish | 21.50% | 23.17% | 23.45% | **+1.94 (+0.54 to +3.34)** |
| Stress field miss | 5.61% | 5.13% | 5.37% | −0.23 (−0.85 to +0.34) |

Paired differences use unrounded rates. Relative to the parent, common
normal finishes with no map were **0.90 km/h slower** (−1.34 to −0.41)
and included **2.17 more minutes circling** (+1.69 to +2.64). Under
stress the differences were −0.63 km/h (−1.57 to +0.42) and +1.15 min
(−0.41 to +2.59). The speed gate used the mean across seeds. Its
interval includes losses above the 1 km/h tolerance.

Extra PPO improved stress completion by 1.62 points (+0.54 to +2.66).
The additional gain of no map over that control was 0.38 points
(−0.74 to +1.60). Extra PPO had the highest normal completion, although
the difference from no map was uncertain, and lost 1.29 km/h on common
normal finishes against the parent. It had already failed the validation
speed gate. No contender demonstrated a simultaneous speed and completion win.

![Confirmation on six new regions](confirmation.png)

| Panel | Field in range | Field missed | Timeout | Automatic diversion at least once |
|---|---:|---:|---:|---:|
| Normal, wider | 19.18% | 0.35% | 0.01% | 20.33% |
| Normal, extra PPO | 18.42% | 0.42% | 0.01% | 19.41% |
| Normal, no map | 18.97% | 0.30% | 0.03% | 19.36% |
| Stress, wider | 68.02% | 5.61% | 0.01% | 61.65% |
| Stress, extra PPO | 66.86% | 5.13% | 0.02% | 59.79% |
| Stress, no map | 66.25% | 5.37% | 0.01% | 59.61% |

The simulated ground reference with drift reduced stress field misses
for wider parents from 5.83% to 3.37% (−2.46 points, −3.14 to −1.80).
Completion changed by +0.08 points (−0.77 to +1.01). Counterfactual
approach failures changed from 36 of 15,087 cutoff flights to 30 of
15,072. Keep this calibration setting optional.

### Completion by forecast condition

Each cell shows wider parent → no map, averaged over all five seeds.
Counts are unique starts, before repeating across policies or seeds.

| Forecast | Starts | Normal | Stress |
|---|---:|---:|---:|
| Blue | 780 | 93.03% → 93.10% | 32.28% → 35.23% |
| Cumulus | 471 | 93.59% → 94.48% | 33.04% → 35.84% |
| Fading | 1,001 | 74.95% → 74.41% | 30.37% → 30.59% |
| High cloud | 594 | 85.22% → 85.45% | 25.29% → 28.55% |
| Cloud streets | 173 | 68.90% → 69.94% | 16.88% → 16.42% |
| Weak | 507 | 66.43% → 67.30% | 19.64% → 20.55% |
| Windy | 570 | 73.12% → 73.61% | 15.72% → 19.30% |

Cloud streets came from only eight region-days. The table is descriptive.
The published seed 4 pilot completed 80.81% of normal and 29.22% of stress
tasks. On stress starts it gained 430 finishes and lost 292 against its
parent. On common normal finishes that specific checkpoint lost 1.17 km/h
and spent 2.56 additional minutes circling. Seed 4 was designated before
training. We did not pick the quickest seed after confirmation.

## 6. Where does the stress gain come from?

Section 3 found that the stress setting's 2.5 times turbulence costs far more than any
other single change. After the confirmation was opened, we flew all 15 pilots on the same
2021 tasks with turbulence separated from the rest, and through large-eddy skies.
Each cell is a five-seed mean of tasks finished.

| Setting | Parent | Extra PPO | No map | No map minus parent | No map minus extra PPO |
|---|---:|---:|---:|---:|---:|
| Normal | 80.46% | 81.15% | 80.70% | +0.24 (−0.44 to +0.91) | −0.45 (−1.08 to +0.15) |
| Normal, 2.5 times turbulence | 57.64% | 60.12% | 60.32% | **+2.68 (+0.93 to +4.51)** | +0.20 (−0.94 to +1.34) |
| Stress | 26.37% | 27.99% | 28.37% | **+2.00 (+0.57 to +3.51)** | +0.38 (−0.74 to +1.60) |
| Stress, normal turbulence | 49.21% | 49.79% | 48.94% | −0.27 (−1.08 to +0.53) | **−0.86 (−1.63 to −0.08)** |
| Large-eddy skies | 59.64% | 60.21% | 58.49% | **−1.16 (−2.11 to −0.21)** | **−1.73 (−2.70 to −0.70)** |

* **The stress gain is a rough-air gain.** It disappears when turbulence returns to normal.
* **The map helps in ordinary turbulence.** Extra PPO finished more tasks than no map in all
  five seeds on each of the three panels with normal turbulence.
* **Extra PPO** beat its parent on normal tasks by 0.69 points (+0.07 to +1.38). On large-eddy skies and
  on stress with normal turbulence its gains were not clear.

For scale, we also flew the conventional pilot and one earlier pilot that is shown the true lift.

| Setting | Conventional | Parent | Extra PPO | No map | Shown the true lift |
|---|---:|---:|---:|---:|---:|
| Normal | 68.12% | 80.46% | 81.15% | 80.70% | 86.33% |
| Normal, 2.5 times turbulence | 47.17% | 57.64% | 60.12% | 60.32% | 76.34% |
| Stress | 20.26% | 26.37% | 27.99% | 28.37% | 43.92% |
| Stress, normal turbulence | 37.04% | 49.21% | 49.79% | 48.94% | 60.23% |

Better information about lift is still worth much more than any recipe here. At 2.5 times, the model's
vertical gusts have a standard deviation of about 1.4 m/s inside a 2 m/s thermal on a day with a
convective velocity scale of 2 m/s. That has not been compared with recordings and may be too strong.

These panels reuse days that were already open and test several comparisons, so they are
strong hints and not a confirmation. The promotion rule was applied as written. The change of default
is a judgement made afterwards. [Every interval, seed and file hash](followup.json).

## Next experiments

1. **Recover cruise time.** Use the same late-flight training horizon and
   compare a sweep of time costs with extra PPO. Score time spent in marginal
   lift after the first full circle, and keep a reserve and field-miss gate.
2. **Validate the gust model.** Compare the variance and time correlation
   of simulated vario and wind errors with suitable instrument recordings,
   then separate horizontal and vertical gust effects before retuning PPO.
3. **Improve lift ranking.** Predict the chance of a sustained climb after
   arrival at a reachable cell. Compare with the calibrated area-average
   labels and a no-map control. Preserve measurement age and dropout.
4. **Stabilize replay and field scoring.** Test fixed-shape inference and
   store chosen commands. Add runway alignment, local terrain and a realistic
   arrival envelope before interpreting field outcomes as landing performance.
5. **Reserve new weather.** The 2021 six-region archive is now used. Future
   promotions need independent days and additional cloud-street examples.

## Data and checks

| Split | All scores | Paired changes | Conditions | Map | Intervals and hashes |
|---|---|---|---|---|---|
| Validation | [CSV](val-scores.csv) | [CSV](val-paired.csv) | [CSV](val-conditions.csv) | [JSON](val-map.json) | [JSON](val.json) |
| Confirmation | [CSV](frontier-scores.csv) | [CSV](frontier-paired.csv) | [CSV](frontier-conditions.csv) | [JSON](frontier-map.json) | [JSON](frontier.json) |

See the [turbulence comparison](turbulence.json), [batch sensitivity](batch.json)
and [full experiment log](../../../experiments/EXPERIMENTS.md). This work
concerns simulation only. It does not validate real-flight guidance.
