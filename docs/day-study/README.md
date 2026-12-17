# Why do so many simulated cross-country tasks go unfinished?

**Keep the autonomous release. Advance SAC with balanced replay to confirmation.** On two test dates it averaged 31.7 finishes per 48 starts versus 27 for the release, with 23.7 versus 17 reserve finishes. Its representative also improved on the original task families. All three seeds lost on the difficult validation date. The preflight planner was overconfident and the simulation still produces unusually long, tight climbing turns. No cockpit or real-flight deployment follows from these results.

![Pilot comparison by test panel](scorecard.png)

## What moved the outcome?

1. **The task matters.** On 24 matched early departures the frozen pilot finished 8 long and 19 short tasks. Across both lengths it finished 9 of 24 on one date and 18 of 24 on the other. The same pilot can look very different depending on which days, times and tasks enter the denominator.
2. **Most missed tasks had a successful path.** At least one of 24 learned pilots finished 20 of the 21 baseline misses, including 15 of 16 missed long tasks. Only the 60 km task on seed 313000007 had no observed finish. [Available witnesses](witnesses.csv) cannot diagnose impossibility. The best individual learned checkpoint finished 35/48. No pilot achieved the hindsight union of 47/48.
3. **The weather model matters.** On those 24 long starts the release finished 8 with the original snapshot, 13 with evolving thermal power and 17 in the compact variant. The latter changes multiple parameters and can change the individual plumes. It does not isolate a mechanism. Simply widening thermals while preserving integrated flux produced 25/48 overall versus 27/48, with 18 versus 17 reserve finishes. The large gain in the [earlier width experiment](../feasibility/README.md) did not recur under this different, flux-controlled protocol.
4. **The pilot still matters.** Balanced replay improved both finishes and reserve across all three training seeds on the primary test. Plain PPO tied for most finishes, but its representative lost two on the original families. TD3 and recurrent PPO did not consistently lead. No method won in every sky.

## Paired flight performance

Each row summarizes 48 identical starts, including both route lengths at 18 UTC. Learners show mean counts across three training seeds. The bracketed values show the actual finishes for each seed. Speed and circling deltas average differences on common finishes within each seed. Positive speed means faster over the declared course. All remaining outcomes were altitude exits. There were zero timeouts.

| Controller | Finishes | Reserve | Floor exits | Δ km/h | Δ circling min |
|---|---:|---:|---:|---:|---:|
| Frozen autonomous | 27 | 17 | 21 | — | — |
| PPO | 32.7 [33, 34, 31] | 21.7 | 15.3 | +0.46 | +0.71 |
| LSTM PPO | 31.0 [32, 34, 27] | 20.3 | 17.0 | +0.24 | +0.97 |
| SAC | 30.0 [31, 30, 29] | 19.7 | 18.0 | +0.41 | +0.38 |
| TD3 | 28.0 [27, 27, 30] | 21.3 | 20.0 | −2.16 | +1.21 |
| SAC with balanced replay | 31.7 [31, 29, 35] | 23.7 | 16.3 | +1.17 | +1.07 |
| SAC with recovery starts | 32.3 [34, 29, 34] | 20.0 | 15.7 | −0.60 | +0.89 |
| SAC with both | 32.7 [29, 34, 35] | 23.3 | 15.3 | −0.85 | +0.96 |
| PPO manager | 32.0 [31, 32, 33] | 21.3 | 16.0 | −0.63 | +1.14 |
| Privileged reference | 30 | 18 | 18 | −0.23 | +1.57 |

[Per-seed paired scores](paired.csv) · [Means](means.csv) · [Validation](validation.csv) · [Test](test.csv) · [Controls](controls.csv) · [Transfer](transfer.csv)

The privileged pilot recovered nine misses and lost six baseline finishes. More accurate lift locations alone did not solve the task. On long baseline failures, 133 distinct lift encounters had enough follow-up to score. Fourteen showed little turn response, 64 showed turning without a 30 m net gain and 55 gained at least 30 m. Six of 16 failures occurred on the final leg. This points toward converting encountered lift into useful height and managing the remaining route. These are diagnostic proxies, not causal attributions.

An encounter requires at least five samples of modeled lift above 1 m/s with no gap over 10 s and 90 s of follow-up from its start. A turn response means at least 12 of the first 45 s above 0.35 radians absolute bank. Height change uses 90 s. A low exit counts a last lift sample below 300 m with over 10 s left. Windows can overlap. Passing through lift can be intentional. The final leg does not establish that the controller attempted final glide. [Day and task breakdown](by-day.csv)

![Matched win and loss for SAC with balanced replay](flights.png)

The chart uses the reserve leader's median validation seed. Within each direction of disagreement it takes the longest declaration then the lowest seed. A finish is entry into the 3 km finish cylinder, so the line can end short of the origin. [Case IDs and fingerprints](examples.csv)

### Why hold promotion?

- The balanced SAC representative recovered eight original-family misses and lost two finishes. It recorded **31 finishes, 26 with reserve, 17 exits** versus **25, 21, 23** for the baseline. On 23 common finishes it averaged +2.21 km/h and 0.39 fewer circling minutes. On compact weather it finished 18/24 versus 17, with 15 versus 11 reserve finishes, but averaged 1.38 km/h slower on 14 common finishes.
- On the shallow validation day all three balanced seeds finished 2/16 versus 3/16. No learned method beat 3/16 on average. Only one checkpoint per method was tested on the two transfer panels. Training seeds do not resolve uncertainty across days.
- The new controllers did more circling on average on shared primary finishes. Balanced SAC reduced mean absolute bank travel only slightly, from 10.93 to 10.76 degrees per second. There is no evidence yet of broadly human-like control.

## Planning and realism

![Fixed declarations and forecast decisions](planning.png)

The planner predicted 77.1% completion across 96 test choices and observed 54.2% (Brier score 0.293). Validation was worse at 67.2% predicted and 15.6% observed. At the 75% cutoff it launched 19 of 24 times, finished 11 with six reserve finishes and earned 23.0 km per offer. Fixed early short tasks earned 26.1 km and late long tasks 32.5 km. The latter is a retrospective winner on two dates. A 90% cutoff declined 21 times.

We also applied the same declarations to every checkpoint without refitting. Only one late launch was needed beyond the primary panel. With the 75% cutoff, PPO and LSTM PPO averaged 11.3 finishes from 19 launches. LSTM PPO earned 25.0 km per offer. Balanced SAC averaged 9.3 finishes, seven with reserve, and 20.0 km. The planner cannot be assumed to transfer unchanged across pilots. [Forecast scores](predictions.csv) · [Decisions](decisions.csv) · [Plans](plans.csv) · [Coupled results](coupled.csv)

In the separate diversion study each rule abandoned 22 of 24 long tasks. Two finished normally. Returning home reached the virtual target 11 times. Choosing the nearest destination reached an alternate 19 times. The remaining flights exited at the altitude floor. Diversions never count as a task finish. [Destination scores](destinations.csv)

The compact weather variant reduced the equal-day tracking loss from 2.18 to 1.97 in development, 2.19 to 2.03 in validation and 2.56 to 1.99 on test. Mean climb duration moved from 303 s to 241 s versus 129 s in archived tracks. Strong encounter frequency moved from 38% to 56% versus 80%. Net climb moved **away** from the observed 1.39 m/s, from 1.26 to 1.06 m/s. The simulated turn radius remained near 66 m versus 126 m observed. Flight logs mix pilots, airframes and missions. Keep compact weather as a test condition. [Development fit](fit.csv) · [Weather comparison](weather.csv) · [Archived aggregates](../realism/observed.csv)

## What to do next

Confirm balanced SAC, PPO and the baseline on new whole dates from multiple seasons, including shallow days. Keep the fixed-task and declared-task scores separate. Refit and calibrate completion by pilot using development-only, leave-one-day-out predictions. Test turn persistence, lift conversion and departures on matched segments alongside actual task outcomes. Require improvements in finishes and reserves that persist on independent weather and inspect shared-flight circling and speed before changing the default. These results support further simulator work only.

## What was tested

The [previous assessment](../feasibility/README.md) found 382 finishes in 720 forced starts. Here we change one question at a time. All runs are simulated. An altitude exit is a crossing below 150 m. Reserve requires a physical finish without ever going below 300 m. Neither a simulated finish nor a diversion establishes a real landing outcome.

### 1. Build and check the sky

The [18 and 19 UTC forecasts](forecast.csv) and [later forecast hours](afternoon.csv) are small, fixed-location extracts from the [archived HRRR inputs](../flight-archive/README.md). Both launch slots use forecasts issued before the first slot. Seven dates are for development, one for validation, two for test. The dates were already studied in the earlier weather work. All new flight seeds are disjoint.

A day offers one closed course with one, two or three intermediate turnpoints. Both lengths start at the origin with the same initial offset, aircraft, pilot noise, wind profile and cycling thermal field. A 60 km domain is sampled once and only the waypoints scale for 33 km. Both start slots close at 21 UTC. They are alternative simulated launch scenarios with correlated perturbations, not an hour of continuous evolution between launches. A common synthetic anomaly changes both slot forecasts. An independently seeded residual then changes the realized wind, depth, heating and cloudiness. The uncertainty ranges are engineering assumptions.

The shared [weather model](../../soaring_rl/envs/realism.py) includes vertical wind structure, gusts, drifting and tilted cycling thermals, compensating sink, obscured lift and decoys. Nominal radius scales with boundary-layer depth, with density inversely proportional to radius squared. The fitted strength multiplier of 2 comes from the [earlier study](../realism/README.md). The paired width sensitivity multiplies core radius by 1.3 and divides peak lift by 1.3², keeping the integrated plume contribution and mean sink profile fixed. Cloud cues stay fixed. This is a sensitivity experiment on the same air mass, not a physically exact transformation.

Separately, six [joint hypotheses](../../experiments/day_extensions.py) vary size, frequency, strength, visibility, ceiling, advection and afternoon weakening. For each date and hypothesis, eight independently seeded tracks contribute up to 30 minutes at 5 s cadence. We reuse the historical ground-track metric and minimize equal-day mean error on the seven development dates only. The loss adds absolute errors in climb rate, climb duration, climbing fraction and probability of a strong encounter scaled by 1 m/s, 120 s, 0.25 and 1. Missing simulated measurements incur the existing penalty. The compact variant changes radius ×0.8, density ×1.5, strength ×1.1, visibility ×0.8, depth ×0.95, drift layer to 750 m and thermal power with the cube root of the forecast heating–depth product. Ceiling and wind do not continuously evolve during a flight. These data cannot separately identify the true atmospheric parameters and pilot behavior.

### 2. Declare before launch

A ridge-regularized logistic regression learns completion from 168 development choices, grouped into 42 offers. Its inputs are forecast depth, heat, cloud, wind magnitude, geometry, start slot and length. It receives neither the realized field nor any outcomes on that day. Each policy maximizes predicted completed kilometres among admissible choices. The cutoffs of 0, 0.75 and 0.90 are fixed illustrative comparisons. Completion per launch, coverage and completed kilometres per offer have different denominators. A decline earns zero. All task choices reuse the same frozen pilot. The four fixed declarations make the cost of selecting a task visible.

An additional experiment redirects the baseline once, after 300 s if indicated altitude drops below 500 m, either to the origin or to the nearest of the origin, turnpoints and leg midpoints. These virtual destinations use 500 m radii. The new target reaches the instruments on the next tick. Clock, motion and weather continue. This rule is only a measurement of an abort option. No trained policy uses it. There is no terrain, airspace, landing surface or traffic verification.

### 3. Establish witnesses

The privileged reference projects every true thermal core 90 s ahead by its advection, tilt at current height, strength cycle and height taper. It replaces the visual cells of the same frozen pilot and flies under the same dynamics. It can be wrong about where the aircraft will be and how much lift it will use. Even perfect plume information at one horizon is no optimal planner. A matching finish establishes feasibility for that task. Shared failures leave feasibility unresolved. Do not use the best result across pilots as an achievable policy score.

### 4–6. Adapt the autonomous pilot

Each method inherits the verified [autonomous neural controller](../../models/autonomous_pilot/) and its eight frames. At 1 Hz it consumes the same indicated measurements as before. A separate head receives the 107-channel visual cockpit including instrument validity, MacCready and thermal estimates, the two motor commands and seven declaration and forecast features. The simulator supplies energy reward during training only. No controller receives the privileged field, a hand-flown recovery or a steering command from a planning solver.

- PPO, recurrent PPO with a 64-unit LSTM, SAC and TD3 hold an additive bank and speed adjustment for four seconds. Maximum normalized offsets are 0.055 and 0.16. The neural motor continues to respond each second. All use two 64-unit hidden layers. This tests adaptation under bounded authority. It does not rank algorithms trained from zero.
- SAC replay uses a 32,768-transition ring. The balanced arms sample half uniformly and divide the rest among available four-second proxies for low altitude, a non-gaining turn and a gaining rollout. Low altitude takes priority. These proxies do not certify successful centering or departure. The independent recovery curriculum draws lower starts of 525–875 m with probability declining from 80% to zero. Uniform, replay-only, curriculum-only and combined runs separate the two changes.
- A hierarchical PPO manager updates a turn-gain and cruise-speed adjustment every 32 s. The motor determines direction and rollout. This is a two-timescale policy, not a waypoint planner. The manager has fewer learning decisions. It shares the same nominal flight-time budget.

Every run receives a nominal 131,072 seconds, truncated at episode boundaries, with the same development scenario stream per training seed. Policies that end early can see different episode counts. PPO uses four epochs per rollout. Off-policy learners start updates after 512 decisions and perform two gradient steps per eight decisions. All use the same per-second discount, learning rate and reward scaling. Update counts, CPU seconds, observed event counts, sampled class counts and actual exposure are in [training.json](training.json). Small sequential inference and simulator steps ran on CPU, one Torch thread per worker. No GPU training was used.

We froze the terminal checkpoint of every run, with no best-of-test selection. All three seeds fly the same 16 validation and 48 primary test starts. The primary panel fixes the 18 UTC launch so no controller can improve by choosing a different task. An additional 48 fresh starts from six historical families in changing and shifted weather and 24 compact-weather starts use one representative per method, the median validation seed by finishes, reserve, then deadline cost. On historical families the forecast is unavailable, so the head gets development mean weather plus the declared course length and deadline. These are small transfer checks. Repeated policies and scenarios sharing a date do not create independent weather days.

## Reproduce

See [the experiment log](../../experiments/EXPERIMENTS.md) for commands, partitions and issues. The historical score locks refer to the training revision `2c27d29`. Subsequent changes explicitly restore the replay class and support isolated output paths. The local training run used 3,142,240 physical seconds across 1,101 completed training episodes. Worker CPU time summed to 4,834 s and total training wall time was 281 s. The checkpoint archives and sampled trajectories remain under ignored `experiments/results/daystudy/`. A fresh checkout requires retraining to regenerate the flight plots. Byte hashes can differ across machines, checkouts and new zip archives.

The training workers serialized their custom replay type under a process-specific module name. We restored it by name on load and repeated every affected validation and test flight. [All 384 reproduced](recheck.csv), including exact elapsed times. Tests and physical scoring use independent waypoint, motion, energy and envelope checks. [Training records](training.json) · [Control lock](controls.json) · [Validation lock](validation.json) · [Test lock](test.json) · [Representatives](representatives.json) · [File manifest](manifest.json)
