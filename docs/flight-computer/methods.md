# Offline flight computer trials

[Study results](README.md) · [Selection rules](protocol.md) · [Source hashes](manifest.json) · [Training records](training.json)

These are synthetic, accelerated experiments with the repository's simulated glider. No LXNAV, XCSoar, live sensor bus, real pilot or aircraft was connected. All policies here have simulated attitude and navigation instruments. They do not constitute a GPS-only system. The simulator has no validated terrain, traffic, landing-option or airspace model. The 300 m line is a benchmark threshold above the model's flat datum.

## A · Observations

The Route comparison uses the Completion weights, Hybrid bank control and low-altitude tracker, and the opt-in route planner. Every task starts from a paired simulator fingerprint. All variants use the same ordered waypoint audit and energy and motion checks. Scores are physical finishes, finishes that never went below 300 m, landouts and timeouts. The mean of seconds divided by the task time limit charges 1 for failures. Lower is better. Time changes average the ratios on mutual finishes. A negative number means faster. Circling counts the union of 35 s windows with at least 270° net heading change.

The six conditions cross visible versus zeroed synthetic cloud grids with three feeds. The original feed already has delayed, noisy gross climb, netto and estimated wind. The sampled panel adds independent Gaussian noise at 1 Hz (3 m per position axis, 0.035 rad heading, 0.018 rad bank, 0.35 m/s true airspeed and 0.009 rad/s yaw rate). The late panel also delays a packet one second and holds the last packet for five seconds every 90 s. The policy, glide guidance, Route and tracker all use the same sampled aircraft state. The task clock, waypoint transitions and synthetic cloud feed remain current. The simulator's own atmospheric sensors retain their existing error models. Errors are assumptions, not measured device specifications. There is no claim of raw instrument parity or of a complete timestamp and validity protocol.

The final two diagnostic replications were added after seeing the 36-course results. They test the same Route pilot without the cloud grid and with a risk-adjusted MacCready rule. They use the same 120 courses as the trained finalists. Neither diagnostic is eligible for automatic promotion.

## B · Sensor reconstruction

[Filter results](filters.csv) report mean per-flight RMSE, including separate cuts for turns, low bank, gusts and outages. Flights have equal weight. There are 1,131,721 aligned samples on 204 archived Route flights. The logged pre-action netto is aligned with the preceding simulated air motion. The scalar output of a three-state steady-state Kalman filter estimates lift using a damped trend and lag state. The two exponential references match the 5 and 35 s time constants in PilotMemory. Entry is the wait after an upward 1 m/s crossing for the indicated value to exceed 1 m/s. Fade uses a downward 0.4 m/s crossing. Both waits are capped at 15 s, including misses. False highs are samples over 1 m/s while truth is under 0.4 m/s.

Wind truth is reconstructed for scoring from integrated positions minus the trapezoidal average of air velocity. A synthetic GPS velocity adds 0.17 m/s noise per component. A separate heading and airspeed vector adds 0.42 m/s noise per component, plus flight-wide random scale and rotation errors. A linear Kalman model estimates a changing horizontal vector and a complex multiplicative sensor bias. This simplification works because the synthetic bias is linear in the observed air vector. It is not a full inertial EKF. The wind model propagates covariance without updates through outages. The lift model reuses held readings. Coverage is scored against nominal 90% intervals or disks. The imported wind signal is the simulator's biased background estimate, which does not measure all horizontal gusts. The independent wind reconstruction has extra synthetic inputs. Only the lift filter and a smoothed version of the existing wind channel were given to the PPO pilots.

## C · Centering

The [240 encounters](centering.csv) cross five conditions, offsets of −90/0/90 m, wind of 0/7 m/s, radius 85/145 m, strength 1.7/2.7 m/s and lag 2/5 s. The shear stress adds 1.5 m/s eastward core translation, a proxy for drift mismatch. The twin adds a second core 180 m east and 95 m north. The fade removes lift at 65 s. The blank has no core. Three methods share the same activation, release and 46 m orbit law. The two alternatives blend the tracker with either the strongest of eight recent azimuth sectors or a discrete posterior over offset, radius and strength. The posterior uses a simplified Gaussian lift profile. Precision is also measured with all three estimates on the very same tracker path while engaged, relative to the first core. Ground truth is used only for simulation and scoring.

Capture requires at least 30 m gained in total-energy height and 270° net heading in the preceding 30 s, at the same sample by 120 s. The reference speed is 25 m/s. The illustrative [shear case](centering.png) has the largest posterior gain relative to the tracker. Its extra 66 m is not the mean treatment effect.

## D · Speed

[Fixed legs](legs.csv) use 648 matched combinations of starting height, distance, along and crosswind, replacement climb, sink multiplier and along-wind bias. Six speeds from 24 to 34 m/s are scored on identical paths with a modeled 0.8 m/s² response, initial bank rollout and kinetic energy cost. The stochastic rule draws 192 correlated distance and climb scenarios per leg and adds a 3,600 s penalty weighted by reserve-loss probability. The rolling proxy uses a noisy climb expectation. These are analytic legs with hypothetical time to replace lost energy, including infeasible arrivals for diagnosis. They do not count as completed tasks. Combining hidden 12% excess sink and a 3 m/s optimistic wind bias increased mean absolute arrival error to 110 m across the methods.

On full courses all four speed variants retain ordinary guidance, turns and departure behavior. They change only the free pilot's speed request in near-level cruise above 650 m when the requested bank is small. Still air and fixed wind-aware settings use 1 m/s. Rolling updates the estimate from positive climb in turns. Cautious reduces this value at lower indicated heights. That last rule is a heuristic, distinct from the Monte Carlo leg score. Each variant can still change the later path through its speed. The screen's best cruise variant lost a reserve finish on the changing panel, so it was tested separately as a diagnostic.

## E and G · Decision replay

The [decision dataset](decisions.csv) uses the first eligible decision per course from 444 earlier Route flights. Require over 4.8 rad of net turning in 25 s, over 20° bank, indicated altitude over 850 m, under 30 km remaining, over 1.6 km to the next waypoint, and no active tracker or glide override. No test uses a future finish to select a course. Replayed requests reproduce the full prefix. At the decision the simulator, RNGs, audit, controller and eight frames are copied. The unmodified continuation must reproduce every recorded field exactly until termination. Diverging paths subsequently encounter different air. This tests a single late-task decision conditional on eligibility.

Route continues as usual. Leave requests a waypoint track at 28 m/s for up to 55 s. Orbit attempts one more turn before that departure, capped at 36 s. Of 127 attempts, 121 reached the heading target after 22 s and six were interrupted. Recenter gives a newly initialized lift tracker up to 40 s. Guidance, waypoint changes or low height can preempt interventions. Flight times include the rollout. The extension also tests 5/15/30 s delayed departure, a 50% blend with baseline commands and ignoring the cue. The delayed learned-policy variants change only the departure cues. One opportunity per course cannot measure repeated contradictions or workload.

A regularized, distance-weighted empirical predictor uses the same 64 earlier decision points for each action. Features include indicated height, recent energy rate and peak, netto, wind projected on course, next and remaining task distance and latest Route margin. Scales are fitted on those courses. The 63 eligible extension courses are held out. [Forecasts](forecasts.csv) give predicted finish and reserve rates, expected deadline fraction and conditional-on-features quantiles for time to **any endpoint**. The central 90% range covered 90.1% of 252 action outcomes. These are correlated outcomes from 63 starts. The [calibration bins](calibration.csv) contain few low predictions. Brier scores were 0.082 versus 0.086 for an action-only prior on finish and 0.138 versus 0.143 on reserve. Those small gains do not establish operational calibration.

An alternative must reduce expected deadline fraction by at least 0.01 and lose at most 0.02 predicted probability on each endpoint. Otherwise the adviser remains silent. The [interactive replay](explorer.html) shows estimates and withholds outcomes until a choice. It stores nothing. The [response comparisons](responses.csv) are simulated. Human reaction, trust, workload and repeat cues remain untested.

## F · Instrument training

Frozen Completion is widened by 15 features per frame, zero-initialized in actor and critic, with the same mask width everywhere. A 32-input deterministic action check on each run found maximum deviation below 0.00000018. Train with a fresh optimizer, 4 environments, 2,048 steps per environment per rollout, 6 epochs, batch 256, gamma 0.995 and learning rate 0.00001 for 65,536 simulator steps on shifted currhard. No checkpoint selection within runs. The original Route controller remains engaged, including its existing low-altitude tracker. The extra centering features are a wind-corrected positive-lift centroid and mass. The speed group includes the polar optimum and recent climb. Arrival uses approximate 24 m/s margins at the next waypoint and finish. Filtered lift includes trend, innovation and smoothed wind.

The first screen tests all combinations listed below with three training seeds, each flying the same 12 courses. These are 36 flights per group and only 12 independent courses. The repeated courses and small screen make these estimates exploratory.

| Inputs | Finish | With reserve | Mean deadline fraction |
|---|---:|---:|---:|
| Extra training, no new inputs | 18 | 13 | .7813 |
| Filtered lift and wind | 18 | 17 | .7593 |
| Thermal centroid | 19 | 18 | .7755 |
| Speed | 14 | 10 | .8152 |
| Arrival | 17 | 10 | .7756 |
| All | 16 | 15 | .7881 |
| All except filtered lift and wind | 14 | 11 | .8150 |
| All except centroid | 20 | 17 | .7471 |
| All except speed | 19 | 15 | .7787 |
| All except arrival | 15 | 14 | .7993 |

Across five seeds the selected group finished 32/60 versus 31/60 with extra training alone. Both had 25 reserve finishes. Median screen pilots were 108130000-no_center and 108150000-base. The [paired screen](screen-paired.csv) lists individual checkpoints and [families](screen-families.csv). Only these two selected checkpoints face independent qualification, so confirmation intervals quantify weather variation for those pilots, not training-seed uncertainty.

## Reproduce

Run from the root in the repository environment. Use a fresh ignored results folder for changed designs. Resuming assumes the same code, seeds and settings. The source helper verifies cached Route traces or rebuilds missing ones from the committed energy study course lists. The generic experiment factory gained an optional wrapper, so older manifests tied to its exact file hash should be reproduced at fda9c0b.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMBA_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
python experiments/fc_sources.py
python experiments/fc_train.py
python experiments/fc_eval.py hardware
python experiments/fc_eval.py screen
python experiments/fc_filters.py
python experiments/fc_center.py
python experiments/fc_legs.py
python experiments/fc_choice.py 9
python experiments/fc_confirm.py
python experiments/fc_followup.py
python experiments/fc_score.py hardware screen confirm advice
python experiments/fc_explorer.py
python experiments/fc_visuals.py center branches scorecard replay
```

Raw traces and checkpoints live under experiments/results/computer. The study uses single-threaded CPU inference per worker. The small single-aircraft policy was faster on CPU in the prior setup checks. Source code, training digests, score tables, case IDs and selected visualizations are kept in Git.
