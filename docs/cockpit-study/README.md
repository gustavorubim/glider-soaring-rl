# Can the autonomous pilot use a flight computer?

**Keep the packaged autonomous pilot.** The full cockpit averaged one more
finish per 120 launches, took 2.44% longer on common finishes and failed
nine of thirteen [promotion checks](decision.json). The clearest improvement
came from restoring a synthetic cloud image that the baseline already had.
The most useful new instrument in isolation was a wind estimator.

[Interactive flight comparison](replay.html) · [Instrument and XCSoar checks](instruments.md) ·
[Study protocol](protocol.md) · [Wind and stochastic study](extra-protocol.md) ·
[Flight archive](../flight-archive/README.md) · [Weather calibration](../realism/README.md)

## Watch the decisions

Open the [standalone replay](replay.html) locally. Pick two pilots, select a
course and scrub both flights to the same second. Compare their tracks,
altitudes and airspeeds against the available speed targets. The four pilots
are the baseline, instruments alone (M0), deterministic MacCready (M2) and
the complete cockpit with synthetic clouds (V). We reran the eight flights
and verified them against the scored records. These examples illustrate
particular outcomes. Use the full panel below to judge performance.

| Course | What to look for |
|---|---|
| [52.1 km, changing wind](shared.gif) · [final frame](shared.png) · [data](shared.json) | All four finish. M2 takes 4,032 s and dips to 354 m. V takes 4,297 s and stays at or above 807 m. The baseline takes 4,213 s. M0 dips below reserve. |
| [90.85 km, shifted weather](shifted.gif) · [final frame](shifted.png) · [data](shifted.json) | V alone finishes, in 5,383 s. Watch how early route choices separate the pilots before the landouts. |

Case 174130034 is closest to the median V/baseline time ratio on common
finishes. Case 175150005 is closest to the median distance among shifted
courses where those two pilots had different outcomes.

![Four synchronized flights in shifted weather](shifted.gif)

## How the pilots compared

Every pilot chose bank and speed directly. Instruments only provided inputs.
We continued the same packaged network with three training seeds per method,
262,144 PPO steps per seed and zero initial weights for additional inputs.
The 21 primary and six follow-up jobs total **7,077,888 transitions**.
No pilot learned from the test courses or the downloaded contest logs.

Each model flew the same 36 validation and 120 test courses. Half the test
courses used changing weather and half used shifted weather, each panel
covering six task families. That gives 4,368 scored flights across 28 models
including the frozen parent. Each course is repeated across training seeds.
The table gives pooled counts. A reserve finish stays at or above 300 m
for the entire task. Cost is the fraction of the deadline used, charging
one for any failure. All test failures were landouts.

![Completion, reserve, weather split and paired elapsed time](scores.png)

| Pilot | Starts | Finishes | Reserve | Landouts | Cost ↓ |
|---|---:|---:|---:|---:|---:|
| Autonomous baseline | 120 | 63 | 57 | 57 | 0.7688 |
| Baseline with extra PPO | 360 | 175 | 154 | 185 | 0.7867 |
| M0 · instrument readings, age and availability | 360 | 122 | 100 | 238 | 0.8308 |
| M1 · add MC setting and aircraft configuration | 360 | 131 | 109 | 229 | 0.8188 |
| M2 · add speed, track and glide margins | 360 | 125 | 107 | 235 | 0.8293 |
| M3 · add recent climb statistics | 360 | 130 | 116 | 230 | 0.8186 |
| T · add filtered wind, lift and thermal center | 360 | 126 | 109 | 234 | 0.8230 |
| V · restore synthetic cloud image | 360 | 192 | 175 | 168 | 0.7699 |

Validation chose V. Its three seeds scored 66, 64 and 62 finishes, with
60, 57 and 58 reserve finishes respectively. The preselected middle
validation seed, 171130000, had **62 finishes and 58 reserve finishes**.
The strongest test seed cannot replace it after scoring.

* **V versus baseline.** Completion improved by 0.83 percentage points
  (95% interval −6.40 to +8.06). Reserve finishes improved by 1.11 points
  (−6.11 to +8.33). Across 150 shared finishes, elapsed time rose 2.44%
  (+0.13 to +5.04%) and circling rose 0.22 minutes (−2.21 to +2.50).
  We cannot rule out a meaningful loss on either weather panel.
* **V versus T.** Restoring the cloud image added 18.33 points of completion
  (+11.39 to +25.00), equivalent to 22 finishes per 120. The parent learned
  with that image, so the gap may include a penalty for removing a familiar
  input. Actual delayed satellite imagery has different information content.
* **MacCready versus M0.** The setting alone added 2.50 points (−3.33 to +8.06).
  Including the polar and glide outputs added 0.83 points versus M0
  (−4.17 to +6.11). Neither result establishes a gain.

Intervals use 6,000 paired resamples of training seeds and courses, stratified
by weather panel and family. Three seeds give limited information about
training variance. The individual contrasts are exploratory. Only the
predeclared nominee could pass the main screen.

[Validation](validation.csv) · [Selection](selection.json) · [Test flights](test.csv) ·
[By seed](per-seed.csv) · [By panel](panels.csv) · [By family](conditions.csv) ·
[Paired intervals](pairs.csv) · [Checkpoint hashes](training.csv)

## Does the pilot use MacCready?

The [polar test](instruments.md#independent-check) matched the pinned XCSoar
calculation to within 1e−9 m/s across 360 cases. In the desktop simulator
replay, all 87 records exposed a setting. Only 32 had airspeed and bank,
and none had measured vario. A flight recorder trace alone cannot supply
the cockpit assumed during training.

On a separate 250-second simulated trace we changed manual MC from zero to
3 m/s, holding everything else fixed. In 166 eligible straight-flight frames
per seed, the displayed speed rose **10.57 m/s**. V changed its speed
command by just **0.064 m/s** in mean absolute terms after applying the
20 m/s floor. M2 changed by 0.018 m/s. The sign varied across V seeds.
This probes local response on one trace. It does not require a good pilot to
track every recommendation. In full test flights V's mean absolute cruise
speed deviation from the displayed target was 6.05 m/s.

In a separate closed-loop check with 12 courses and three seeds per condition,
V finished 18/36 with the usual schedule, 17 with zero MC, 18 with high MC
and 15 with missing settings. M2 finished 16, 12, 15 and 14 respectively.
Small control changes can alter the whole path. These few courses cannot
establish a preferred fixed setting.

[Fixed-state response](sensitivity.csv) · [Closed-loop results](stress-summary.csv) ·
[All 288 stress flights](stress.csv)

## Does uncertainty help?

[XCSoar 7.46.1 includes a horizontal wind EKF](https://github.com/XCSoar/XCSoar/blob/v7.46.1/src/Computer/Wind/WindEKF.cpp).
[LXNAV describes HAWK](https://gliding.lxnav.com/products/sxhawk/) as a
three-dimensional wind estimation system. Our [independent filter](../../experiments/cockpit_uncertainty.py)
uses ground velocity and true airspeed to estimate east and north wind and
an airspeed scale factor. It rejects large innovations and withholds the
estimate until enough recent data arrive. Vertical lift still uses filtered
netto. The simulator lacks a validated inertial and air-data stream for
a HAWK-equivalent test.

![Wind errors on matched test tracks](wind-estimation.png)

On 13,800 matched seconds from 12 diagnostic flights, horizontal wind vector
RMSE fell from **1.66 m/s** for reported wind to **1.00** for simple fusion
and **0.50** for the EKF. The nominal 95% ellipse covered 99.5%, suggesting
conservative uncertainty on these simulated samples. Only this offline
check uses true wind for scoring. [Wind errors](wind-errors.csv)

The additional stochastic solver compares speeds from 20 to 34 m/s in
eight wind and replacement-climb scenarios. It trades mean time against
the mean of the two slowest cases and a penalty for projected reserve
shortfall. It recomputes every five seconds and on setting or leg changes.
Its recommendation differed from deterministic MC by 3.02 m/s on average
in absolute terms. The solver covers one leg, assumes no lift in transit
and uses uncalibrated scenario probabilities. The policy can ignore it.

![Paired differences for the filter and solver](uncertainty.png)

| Pilot | Finishes / 360 | Reserve | Landouts | Cost ↓ | Time vs baseline on common finishes |
|---|---:|---:|---:|---:|---:|
| V | 192 | 175 | 168 | 0.7699 | +2.44% |
| V with EKF | 168 | 150 | 192 | 0.7853 | −3.4% |
| V with EKF and stochastic solver | 165 | 150 | 195 | 0.7935 | −1.8% |

**A better wind estimate did not yield a better pilot.** The EKF variant
finished 6.67 percentage points fewer courses than V (interval −13.06 to
−0.56). The stochastic variant finished 0.83 points fewer than EKF alone
(−7.23 to +5.00). The solver differed from standard MC by at least 2 m/s
on 50.3% of its available test seconds. Its pilot achieved 121/180 finishes
in changing conditions and only 44/180 in shifted weather, compared with
130 and 62 for V. Faster shared finishes exclude landouts and cannot offset
that gap. These are exploratory comparisons of retrained policies. They
do not isolate which feature changed an individual action.

[All six follow-up models](extra-weights.json) · [Validation](extra-validation.csv) ·
[Test](extra-test.csv) · [By seed](extra-seeds.csv) · [Paired intervals](extra-pairs.csv)

## Can this transfer to historical weather?

The [Florida archive](../flight-archive/README.md) contains 478 flight logs
and 1,084,736 retained GPS fixes across ten March contest dates. It pairs
each fix with forecast and cloud data using modeled delivery times. The
median satellite scan age was 17.4 minutes. We used aggregates for calibration
and kept the raw tracks local. A contest pilot's route is a selected sample
of weather. A location nobody visited cannot be labeled as sink.

The [optional simulator](../realism/README.md) models wind shear, clustered
and drifting lift, correlated gusts and imperfect visual cues. The fitted
strength scale of 2.0 hit the top of the development grid. On the two test
dates it reduced the composite discrepancy from 2.91 to 1.33. On validation
it worsened it from 2.23 to 2.33. Climbs still lasted 203 s versus 129 s
in contest tracks. Ground speed averaged 23.09 versus 34.45 m/s. Aircraft,
pilot, task and atmospheric differences are confounded. Sensor delays and
aircraft response still need direct measurements. Phase 4 remains partial.

![Simulated and recorded flight windows](../realism/flight-comparison.png)

We also flew five validation-selected representatives on 24 matching simulated
triangles with three 25 km legs in this fitted atmosphere. We used twelve
launches each under the March 18 and March 20, 2026 18 UTC backgrounds.
The baseline and V both finished **10/24**, with seven and six reserve
finishes respectively. M0, M2 and T finished eight, ten and seven with
five reserve finishes each. All other flights landed out. V beat the baseline
4–2 on day one and lost 6–8 on day two. Two independent days provide a
transfer check only. [Summary](transfer-summary.csv) · [120 flights](transfer.csv)

## Next experiment

1. Train a common parent across missing, noisy and delayed cloud cues.
   Compare a synthetic image against a causal weather-derived probability
   map and no map. Hold out entire days and regions. Include a fresh-start
   control to separate a dependence on the old input layout from actual
   predictive value.
2. Give the network auxiliary training targets for future energy loss,
   climb prospects and reserve at the next waypoint. Generate labels only
   from completed training trajectories. Keep action selection autonomous.
   Measure whether MC sensitivity increases specifically when the setting
   has decision value. Compare the EKF and the solver again under matched
   cloud information.
3. Collect synchronized simulator and consented, instrumented aircraft
   replays to measure real packet timing, sensor biases, configuration and
   outages. Check predictions on held-out days before testing any display.
   These studies support simulator research only.

## Reproduce

Use the repository's development environment from the root. The primary
and follow-up protocols fix seeds, data splits and budgets. We used parallel
CPU workers with one Torch thread per worker. Reduce the worker counts for
smaller machines. The desktop capture and native reference checks have
[separate instructions](instruments.md). Prepare the archive and realism
studies before running transfer. Training weights and raw caches stay under
the ignored `experiments/results/`. The comparison tables, interactive HTML
and figures are available without training.

```sh
python experiments/cockpit_replay.py
python experiments/cockpit_polar.py
python experiments/cockpit_train.py --workers 21
python experiments/cockpit_eval.py both --workers 20
python experiments/cockpit_stress.py --workers 4
python experiments/cockpit_extra.py --workers 6
python experiments/cockpit_filtercheck.py
python experiments/cockpit_transfer.py --workers 2
python experiments/cockpit_report.py
python experiments/cockpit_visuals.py --replay
python experiments/cockpit_visuals.py --plots uncertainty
python experiments/cockpit_dashboard.py
python experiments/cockpit_report.py
```

[Runtime, starts and SHA-256 checksums](manifest.json) ·
[Experiment log](../../experiments/EXPERIMENTS.md)
