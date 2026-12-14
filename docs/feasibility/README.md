# Why does the autonomous pilot finish about half the tasks?

**The benchmark mixes plausible racing tasks and deliberately hard conditions.
The current pilot also misses flights that other pilots can finish.** The
strongest measured sensitivity was to usable lift. This audit does not
establish an upper bound on physical feasibility or identify a winning
learning algorithm.

![Test mix and matched changes](assessment.png)

## What the score counts

The [independent scorer](../../experiments/overnight/audit.py) requires
the start, ordered turnpoints and finish in time. Below 150 m it ends the
episode and records `landed_out`. Reserve requires an actual finish with no
dip below 300 m. The pilot starts airborne. It cannot wait on the ground,
decline the day, select a different task or declare an early return. There
is no alternate landing score. A pilot returning to the start without
the required turnpoints would fail the assigned task. The simulator never
observes where the aircraft ultimately lands.

Six separate 120-course test sets used the same checkpoint SHA-256. We
checked unique launch seeds and fingerprints, regenerated geometry and
verified the distances, deadlines and point counts. The baseline finished
**382/720 (53.1%)**. Of those, 350 kept the reserve. All 338 other flights
hit the altitude floor, including 105 before the first turnpoint and 91
on the last leg. None timed out. Median progress on failures was 46%.
[Per-flight audit](launches.csv) · [By family](families.csv)

| Panel | Finishes | Reserve | Altitude exits | Timeouts |
|---|---:|---:|---:|---:|
| Changing | 270/360 | 247 | 90 | 0 |
| Shifted | 112/360 | 103 | 248 | 0 |

The panels differ both in tasks and weather. The shifted sky lowers the
bottom of the starting-height distribution, extends instrument lag,
accelerates thermal strength changes and makes visual cues less reliable.
The two panels also swap easy and long courses for narrow and combined
conditions. The 44-point gap cannot be attributed to any one factor.
The four shared families alone scored 164/240 versus 111/240 on different
draws. In the changing panel even the long family averaged 162 km and
finished 46/60. On shifted narrow and combined tasks the baseline finished
just 1/120. Removing those two families retrospectively gives 381/600,
or 63.5%, which still leaves substantial room for improvement.

### Are the scenarios realistic?

The [generator](../../soaring_rl/envs/task_generator.py) explicitly marks
the 100 m median radius, two cores per square kilometre pairing as a stress
case. The [task review](../task_review.md) explains why this combination
needs scrutiny. The simulator samples core top heights from 2–3 km and
does not jointly condition radius, density, strength and task length on
a forecast day. [NASA's updraft model](https://ntrs.nasa.gov/citations/20060004052)
relates several of these properties to common convective parameters. A small
radius alone does not prove a real sky impossible. Furthermore, the
[Florida validation](../realism/README.md) still finds substantial
differences in climb duration and ground speed. Aircraft and task differences
make attribution difficult. Do not increase the radius simply to raise scores.

## Preflight selection

The [FAA cross-country soaring chapter](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/glider_handbook/gfh_chapter_11.pdf)
discusses weather briefing and route planning. Here we can ask a narrower
question. Could prelaunch information distinguish a promising simulated
offer from a difficult one for this specific pilot?

We fitted a regularized logistic model on five studies and ranked the
sixth, rotating over all six. The route variables were length and number
of turnpoints. The weather variables were nominal radius, nominal density
and reference wind speed. The model never sees thermal locations, realized
lift or the flight outcome for its held-out study. For the noisy version
we perturbed radius and density multiplicatively with normal log errors
of 0.25 and 0.35 and wind additively with 0.75 m/s standard deviation,
clipped below at zero. These choices are illustrative. They are not fitted
to an actual forecast service. The exact parameter version uses simulator
privileges unavailable in practice. No cloud ceiling variation was used
as a forecast feature.

| Ranking rule | Accepted | Finished | Conditional success | Reserve | Missed successes among declined offers |
|---|---:|---:|---:|---:|---:|
| Accept all | 720 | 382 | 53.1% | 350 | 0 |
| Route only, top half | 360 | 210 | 58.3% | 194 | 172 |
| Noisy weather + route, top half | 360 | 269 | 74.7% | 253 | 113 |
| Exact weather parameters + route, top half | 360 | 307 | 85.3% | 290 | 75 |
| Noisy weather + route, top quarter | 180 | 148 | 82.2% | 141 | 234 |

The model ranks a batch of offers retrospectively. A pilot cannot know
a season's ranking in advance. The outcome suggests a prospective
forecast study using a threshold fixed before test. The pilot's flying
skill did not change. Accepting the top half with noisy information
completed only 269 of 720 offers overall. [Full coverage curve](selection.csv)

## What the human tracks establish

Of 478 retained recordings in our [Florida archive](../flight-archive/README.md),
448 went at least 20 km from their first GPS fix. Of those, 438 ended
within 1 km, 442 within 3 km and 442 within 5 km. This is a great-circle
first-to-last position proxy. We did not classify task completion, actual
touchdowns, early returns, engine use or interrupted recordings. Ten
selected March competition days, differing aircraft, uploaded tracks and
possible duplicate recorders prevent estimating an off-field rate for all
pilots. No personal data is published. [Aggregate sensitivity](returns.csv)

## Paired tests on the latest 120 launches

We ran 600 additional flights after seeing the [predictive results](../predictive/README.md).
Each run verified its original launch fingerprint before the intervention,
or matched that fingerprint exactly for the alternative pilot. The network
and aircraft were frozen. The first row reuses the original scores.
All timeouts were zero. Gains and losses count pairs where only one finished.

| Change | Finished | Reserve | Altitude exits | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| Original baseline | 69 | 67 | 51 | — | — |
| Assisted Hybrid + Route | 76 | 70 | 44 | 15 | 8 |
| Move all turnpoints 40% closer to the start | 79 | 74 | 41 | 17 | 7 |
| Mark every source at its true position and mean strength | 66 | 60 | 54 | 7 | 10 |
| Increase each thermal radius 50% | 102 | 98 | 18 | 33 | 0 |
| Shorter task and wider cores | 104 | 100 | 16 | 35 | 0 |

- **Pilot limitations.** Of the 51 original failures, 25 were finished by
  at least one of twelve alternate autonomous cockpit checkpoints on exactly
  the same course and sky. The assisted Hybrid + Route pilot added one
  further case. This establishes at least 26 recoverable failures. It is
  an after-the-fact union of successes. No single pilot achieved all of
  them. The remaining 25 are unresolved. Seventeen came from narrow or
  combined conditions. None is proven physically impossible.
- **Paired efficiency.** Hybrid + Route, a different checkpoint with external
  guidance, averaged 8.84% less elapsed time and 4.34 minutes more circling
  on 61 shared finishes. The mean paired course speed difference was
  +6.60 km/h. It gained 15 and lost eight finishes (two-sided exact
  discordant-pair p = 0.21). It is a feasibility witness, not a controlled
  algorithm comparison.
- **Task design.** Shortening kept the original atmosphere, start, heading,
  waypoint count and cylinder radii. The deadline followed the existing
  25 km/h rule with a two-hour minimum. Shortening changes the route through
  the lift, so it can lose previously successful cases. Its net gain of
  ten has p = 0.064. No direct speed comparison is appropriate across
  different route lengths.
- **Lift accessibility.** Widening left centers, peak strengths, timing,
  drift, start and cloud cues unchanged. It made lift easier to encounter
  and turn in, while increasing integrated lift. The result combines those
  effects and is not a calibration recommendation. Wider lift rescued 33
  and lost zero finishes (p < 0.000001). Shared finishes took 5.5% longer.
  The original narrow subset still finished only 2/10 after widening.
- **Cue sensitivity.** A separate post-hoc probe replaced only the cloud
  cues with all true source centers and mean strengths, retaining the
  coarse, heading-relative raster. Actual instantaneous lift and future
  conditions remained hidden. The pilot gained seven and lost ten. This
  altered the input distribution it learned. It does not rule out better
  sensing, different training or within-thermal control. This artificial
  cue probe is excluded from the count of ordinary-information alternatives.

These are exploratory, unadjusted comparisons. The effects overlap. In
particular, 23 of the 33 cases recovered by widening had already been
finished by a different pilot on the original task. Do not add the effects
or divide them into mutually exclusive weather and learning percentages.

[Case-level comparisons](cases.csv) · [Matched interventions](matched.csv) ·
[Artificial cues](cues.csv) · [Effects and paired times](effects.csv)

## What to test next

1. Preserve the current forced-launch benchmark for robustness. Add a
   separate day-level experiment with forecasts available at declaration,
   a fixed long task, shorter routes, delay, decline, return to base and
   alternate options. Score declared completion, abort and return,
   altitude-floor exits, reserve, launch coverage and useful distance
   per offered day separately. Use whole held-out days. A policy that
   declines everything must not win.
2. Calibrate thermal width, frequency, climb strength, cloud visibility,
   drift, usable ceiling and day length jointly. Before tuning control,
   quantify missed encounters, entries without sustained gain, departures
   below reserve and failures on final glide. Use equal-energy sensitivity
   tests and a privileged planning reference to bound feasible tasks.
3. On matched tasks that other pilots demonstrably complete, test a
   recurrent PPO pilot and [SAC](https://proceedings.mlr.press/v80/haarnoja18b.html)
   with uniform replay. Then compare replay balanced across rare recovery,
   failed centering and successful departure episodes. Add
   [TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) as a deterministic
   continuous-control comparison. Match observations, reward, training
   transitions, initialization budget and evaluation seeds. Report training
   compute and wall time separately. Include a fresh untouched test panel.
   No new RL algorithm was trained in this assessment.

## Reproduce

Use the development Python environment from the repository root. The
[flight archive](../flight-archive/README.md) is needed only to recompute
the aggregate GPS proxy. Without local tracks the report retains the
existing aggregate table. No personal fixes are tracked.

```sh
python experiments/feasibility_flights.py --workers 20
python experiments/feasibility_cues.py --workers 20
python experiments/feasibility_report.py
python -m pytest -q
ruff check .
```

[Model and source hashes](inputs.json) · [Report manifest](manifest.json) ·
[Experiment log](../../experiments/EXPERIMENTS.md)
