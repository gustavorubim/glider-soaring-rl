# Adaptive bank control in cross-country soaring

**Keep original Completion with whole-route guidance as the default.** Adaptive Completion is the strongest candidate for another flight-behavior study. It flew longer straight stretches and made far fewer abrupt corrections, but still lost four sparse-lift finishes on balance. No replacement met the agreed reliability standard.

Across 120 new matched starts, adaptive Completion made **59 finishes without dipping below 300 m**, the highest count of the six combinations. Fixed-filter Cruise finished the most courses overall, **65**, one ahead of the incumbent. Neither result established a reliable advantage.

![Held-out course and isolated lift comparison](scorecard.png)

## Watch the same flight six ways

All six controllers flew the same 96.5 km task on the same weather clock, seed 84110015. Blue is original, green is the fixed 50% filter and orange is adaptive. The close-ups follow each aircraft individually. The green discs indicate simulated thermal radii and relative strength for the viewer. The pilots receive their normal observations.

| Pilot | Full task | First two minutes | Two minutes in lift |
|---|---|---|---|
| Completion | [Watch](completion-shared.mp4) · [Tracks](completion-shared.png) | [Watch](completion-bank.mp4) · [Bank traces](completion-bank.png) | [Watch](completion-climb.mp4) · [Bank traces](completion-climb.png) |
| Cruise | [Watch](cruise-shared.mp4) · [Tracks](cruise-shared.png) | [Watch](cruise-bank.mp4) · [Bank traces](cruise-bank.png) | [Watch](cruise-climb.mp4) · [Bank traces](cruise-climb.png) |

![Three Completion controllers on one course](completion-shared.png)

The adaptive pilot finished first among Completion variants here in 105 min 46 s, ahead of original at 116 min 37 s and fixed at 126 min 46 s. On this very same route, adaptive Cruise finished last among Cruise variants. This example illustrates how a bank change can alter the route and the next lift encounter. Use the full panel for the deployment decision.

We selected the shared flight closest to the median of the two originals’ mean times among non-easy tasks with at least four task points that all six finished. Each thermal close-up maximizes the combined energy gain of its three flights over the same 120 seconds. For cases where only one of adaptive and original finished, the example is closest to the median winning time in its group. The [case list](cases.json) gives the starts and replay windows.

| Pilot | Adaptive finishes where original lands out | Original finishes where adaptive lands out |
|---|---|---|
| Completion | [85110010 · 79 km](completion-gain.png) | [85110018 · 80 km](completion-loss.png) |
| Cruise | [84110014 · 113 km](cruise-gain.png) | [84130008 · 72 km](cruise-loss.png) |

## What changed in flight

Each row covers 120 new starts. Parentheses show how many finishes maintained the 300 m reserve throughout. Every failure was a landout. There were no timeouts. The final two columns compare flights that both the treatment and its own pilot’s original completed. Time is the mean of the individual percentage changes. Speed is the mean change in course speed.

| Pilot | Control | Changing / 60 | Shifted / 60 | Landouts | Shared finishes | Time change | Speed change |
|---|---|---:|---:|---:|---:|---:|---:|
| Completion | Original | 45 (39) | 19 (12) | 56 | — | — | — |
| Completion | Fixed | 41 (39) | 13 (11) | 66 | 47 | +8.0% | −3.32 km/h |
| Completion | Adaptive | 42 (42) | 22 (17) | 56 | 54 | +2.4% | −0.95 km/h |
| Cruise | Original | 42 (39) | 15 (12) | 63 | — | — | — |
| Cruise | Fixed | 46 (43) | 19 (15) | 55 | 47 | +8.9% | −3.44 km/h |
| Cruise | Adaptive | 45 (43) | 16 (11) | 59 | 46 | +1.3% | −0.56 km/h |

**Gliding and bank control.** Adaptive Completion reduced rapid reversals by 75.3% and bank travel per second by 53.4%. Adaptive Cruise reduced them by 73.0% and 51.2%. Each adaptive pilot reduced bank travel on all 120 starts versus its original. The median longest stretch with bank below 15° and track within 15° of the waypoint rose from 148 to 332 seconds for Completion and from 134 to 290 seconds for Cruise. The fixed filter suppressed more corrections but cost more time. On shared finishes, adaptive beat fixed on time by 3.0% for Completion and 5.4% for Cruise.

**Leaving thermals.** The extra straight flight did not demonstrate more selective circling. On the 54 shared Completion finishes, the benchmark counted 8.8 more minutes of sustained turns with adaptive control. A heading-only check with 35-second windows put the increase at 1.4 minutes. For Cruise those increases were 9.8 and 0.5 minutes. Completion’s time in qualifying turns that ended with no net energy gain rose from 43 to 72 seconds per shared finish. These counts depend on how interrupted turns are classified. They give little reason to expect smoothing alone to fix late departures.

## Why the default stays

![Paired intervals for changes in completion and reserve](intervals.png)

- **Adaptive Completion** rescued ten courses and lost ten others. The pooled finish difference was zero with a 95% interval of −6.7 to +6.7 percentage points. The reserve difference was +6.7 points with an interval of −0.8 to +14.2. The finish intervals were −11.7 to +1.7 on changing weather and −6.7 to +16.7 on shifted weather. Both lower bounds missed the −2 point requirement. Sparse-lift finishes fell from 7 to 3 out of 20 while many-turnpoint finishes rose from 11 to 13 out of 20. These small family counts are warnings to investigate.
- **Fixed Cruise** edged original Completion by one finish, winning 11 and losing 10 head-to-head. Its finish difference interval spanned −6.7 to +8.3 points. It took 6.9% longer on their 54 shared finishes. Original Completion also had the best mean deadline fraction across all starts at 0.730, followed by adaptive Completion at 0.736 and fixed Cruise at 0.743. Lower is better.
- **Adaptive Cruise** gained four finishes against its own original and lost four against fixed Cruise on balance. Its apparent development advantage shrank on new courses. Against the incumbent, it finished three fewer courses. None of the six combinations completed any of the ten shifted narrow-lift tasks.

### What the dedicated thermal tests explain

The five-radius sweep used 40 approaches per radius for each combination. At 140 m, adaptive Completion matched original on captures (38/40), while fixed captured 32/40. Mean energy gain at 120 s was 90.0 m adaptive, 95.4 m original and 61.4 m fixed. Within a minute after lift disappeared, 39 adaptive flights aligned with the outbound leg, versus 33 original and 39 fixed. This measures response to disappearing lift. It does not test the decision to leave useful lift early.

No controller captured a 100 m column in the sweep. All captured all 40 at 180 m. The initial two-radius test had one miss at 180 m for original Completion on different approaches. Keep the 100 m case as a diagnostic. Before penalizing missed climbs, test achievable capture with a reference turn under the same dynamics, speed, wind and offset.

**Next study.** Train with adaptive response active so the pilot experiences its actual roll delay. Compare against an equally trained original-control pilot. Emphasize sparse routes and 120–160 m cores, and vary remaining distance and altitude at the same lift encounter. Measure whether the pilot leaves sooner when it can already reach the next objective with reserve. Use new seeds and multiple training runs, then apply the same reliability rule. Human trace comparisons are still needed to claim human-like flight.

### Development results

These 960 records are separate from the 720 qualification flights. Counts show finishes (reserve finishes) per 120 starts. The 75% filter was a development sensitivity check.

| Pilot | Original | Fixed 50% | Adaptive | Light 75% |
|---|---:|---:|---:|---:|
| Completion | 34 (30) | 34 (27) | 26 (24) | 29 (25) |
| Cruise | 29 (24) | 28 (25) | 40 (29) | 38 (34) |

## Protocol

The [runner](../../experiments/phase_study.py) freezes both packaged PPO networks and their route guidance. Observation, physics, controller evaluation and speed requests stay at 1 Hz. The study changes only the bank target during PPO control. Guidance takes priority and resets the filter. The [adaptive response](../../experiments/phase_bank.py) updates the previous target toward the new request with these weights.

| Controller state | New request weight | Trigger |
|---|---:|---|
| Glide | 50% | No stronger cue |
| Search | 68% | Recent lift or filtered netto above 0.28 m/s |
| Turn entry | 90% | Sustained bank demand, existing bank or recent lift with a turn request |
| Center | 70% | Recent lift and ≥23° achieved bank |
| Exit | 88% | Bank ≥18° during a turn and a request to level or reverse |
| Waypoint | 90% | Inside 950 m of the target or just past a waypoint |

Turn, lift and waypoint state persist briefly to reduce switching. The first command passes through. These states describe control response. They cannot identify the pilot’s intent. The controller uses bank, requested bank, sensed climb and lift, waypoint index and distance. It cannot see true core locations, weather evolution or outcomes. The fixed filter uses 50% in every phase. The lighter control gives each new bank request 75% weight.

### What was held out

- **Development** used the previous 120 shifted starts on both pilots with original, fixed, light and adaptive control. The study checked the prior runtime, model and dependency hashes, seed list and first-course replay. Four original/fixed traces were recomputed and matched exactly in every array. The other 476 original/fixed records came from the previous study. Development totals include each flight once.
- **Qualification** used 120 new starts per pilot and controller, all flown from scratch. The changing panel includes ordinary, sparse, windy, easy, many-turnpoint and long-course tasks. The shifted panel includes ordinary, sparse, windy, narrow, many-turnpoint and combined conditions. Each panel has ten starts per family. The profiles differ in task mix as well as instrument and sky settings. Paired comparisons are within each panel. The controller parameters and seed lists were fixed before scoring development and qualification. The 75% treatment is exploratory only.
- **Decision rule** follows the [previous plan](../generalist-review/PLAN.md). Require the lower paired 95% bounds above −2 percentage points for both physical completion and reserve completion on each fresh panel, with a replicated reduction of at least 25% in rapid reversals. Compare each control to its own pilot's original and evaluate potential replacements against original Completion. A failure to clear the threshold leaves the incumbent in place. Small samples can leave useful changes unresolved.
- **Uncertainty** uses 20,000 bootstrap draws of matched starts within panel and family. Independent simulation seeds are the resampling units. The intervals describe these task families and frozen networks. They do not include variability from retraining. Times and circling differences are paired on shared finishes only. The all-start time score charges each landout or timeout a full deadline.
- **Motion** uses achieved bank from one-second steps during policy control, with equal weight for each flight. A rapid reversal is two opposite changes of at least 10° on adjacent seconds. A wider sensitivity check allows up to four seconds between qualifying changes. The independent scorer checks course order, altitude, deadline, energy and maneuver limits. The [analysis](../../experiments/phase_analysis.py) replays the adaptive decisions from logged cockpit values, verifies speed requests and reconciles achieved motion and outcomes. Smoother motion alone does not establish human equivalence.
- **Circling** in the release benchmark requires uninterrupted same-direction turns of at least 270° at ≥15° bank. A smoother controller can reduce threshold crossings. We also count the union of qualifying windows separately for widths of 25, 35 and 45 seconds, requiring ≥270° net heading change, independent of bank. Neither metric directly measures time wasted in lift.

### Controlled lift encounters

The [drill](../../experiments/phase_drills.py) places a single unmarked column 250 m ahead on the first leg, with a launch altitude of 800 m and initial airspeed of 25 m/s. The column has a 2.4 m/s nominal peak and a 2,200 m top. The wind reference is 0 or 2 m/s and the lateral offset is −60, −30, 0, 30 or 60 m. Four noise and aircraft draws per combination give 40 approaches. The lift is removed after 120 seconds and flight continues for 60 more seconds.

A capture requires at least 30 m of gain over launch in altitude plus kinetic energy expressed as height, together with at least 270° of net turning in the preceding 30 seconds. The exit measure requires five consecutive seconds within 20° of the outbound heading with bank below 15°. Already-aligned passes count too. The radius sweep uses the same 40 seeds for all five radii. The earlier two-radius pilot used separate seeds at 180 m and repeated the same 100 m cases. The tables keep them separate. This artificial disappearance isolates response timing and is not a model of typical thermal lifetime.


## Reproduction and data

Run from the repository root after `uv sync --dev`. The study used the project virtual environment, 22 CPU workers on the course runs and one Torch thread per worker. No weights were trained. The replay writer needs an H.264 encoder. On a new checkout, add `--rerun-controls` to the first command to bypass reuse of the previous study. The runner resumes existing files under the same frozen manifest.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
uv run python experiments/phase_study.py --jobs 22
uv run python experiments/phase_drills.py
uv run python experiments/phase_drills.py --sweep
uv run python experiments/phase_analysis.py
uv run python experiments/phase_intervals.py
uv run python experiments/phase_replays.py
```

The [manifest](manifest.json) records runtime versions, input hashes, levels, exact seeds and waypoint counts. The [flight table](flights.csv) supports the [panel](summary.csv), [family](families.csv) and [paired](paired.csv) summaries. In paired results, `original` refers to the same pilot and `completion-original` compares Cruise with the incumbent. Finish and reserve deltas are fractions. The [two-radius test](drills.csv) and [radius sweep](radius-sweep.csv) are separate. The 240 repeated 100 m records count once in the sweep. Raw traces and turn events stay in ignored results directories.
