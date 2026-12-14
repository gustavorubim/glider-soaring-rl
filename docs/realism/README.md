# How well does a weather-conditioned simulator reproduce Florida flights?

**Keep this simulator opt-in.** A single fitted plume-strength multiplier improved
the match on two held-out contest dates. Typical climbs still lasted much longer
than in the logs, and the same fit did worse on the validation date. This measures
the joint behavior of the pilot, aircraft, tasks and atmosphere. It does not
establish a better policy or a validated model of a real aircraft.

[Flight comparison](flight-comparison.png) · [Wind profiles](wind.png) ·
[Source data and availability](../flight-archive/README.md)

## Flight comparison

![Observed and simulated flight summaries on two test days](flight-comparison.png)

The archive contains 478 flight logs over ten contest days. There were 456 usable
windows from 18:00 to 18:30 UTC, including 93 on the two test dates. We retained
all flights on a given day in a single split. We ran the frozen packaged autonomous
pilot for up to 30 minutes per simulated launch on 25 km triangle legs, using its
eight-frame `PilotPanel` and unchanged commands. These are short simulation
windows. They do not replicate the contest tasks or the pilots' aircraft.

Every weather-conditioned launch uses the archive's fixed-location HRRR background
valid at 18 UTC. The wind anchor approximates the 925 hPa level by 750 m AGL. The
boundary-layer depth sets the distribution of column tops. Positive heat flux times
depth supplies a cube-root strength scale. Total cloud percentage controls the
probability of imperfect visual cues. A single snapshot drives the half-hour.
The simulated field evolves independently. No observed future climb enters the
actor. The original shifted sky draws its own weather on the same seeded tasks.

| Equal-weight test day means | Contest tracks | Original shifted | Weather only | After fitting |
|---|---:|---:|---:|---:|
| Net climb (m/s) | 1.39 | 0.89 | 0.84 | 1.10 |
| Climb duration (s) | 129 | 316 | 237 | 203 |
| Ground speed (m/s) | 34.45 | 23.05 | 22.48 | 23.09 |
| At least one turning climb ≥ 1.5 m/s | 80.5% | 25.0% | 6.3% | 56.3% |
| Proxy discrepancy, lower is better | — | 2.91 | 2.46 | 1.33 |
| Test windows ending early | — | 6/16 | 9/16 | 7/16 |

**Selection.** The seven development days used four seeds per day for each of
four multipliers (0.70, 1.00, 1.45, 2.00). We selected the minimum mean daily
discrepancy and froze the result before scoring March 17 (validation), March 18
and March 20, 2026 (test). Each of these three days used eight matched launches
for each of three simulator variants, for 184 simulated windows in all. The
chosen value of 2.00 sits at the upper end of the search range. This parameter
can absorb differences in pilot skill, task difficulty, aircraft and model
structure. It is not a measured thermal-strength correction.

The discrepancy sums absolute differences in mean climb (per 1 m/s), duration
(per 120 s), climbing fraction (per 0.25) and strong encounter probability
(per 1.0). A missing simulated metric incurs two units when the observed metric
exists. Daily values on the two test dates were 0.86 and 1.81 after fitting.
On March 17 the fitted value was **2.33**, versus **2.23** in the original
sky and **2.17** using weather alone. Even the fitted test flights were about
74 seconds too long per typical climb. The model also flew slower and tighter turns. The original shifted sky
matched cruise loss and turn radius better. Aircraft and route differences
complicate both comparisons.

[Observed](observed.csv) · [Fit grid](fit.csv) · [Frozen settings](frozen.json) ·
[Held-out runs](held-out.csv) · [Distributions](distributions.csv) ·
[Event probabilities](encounters.csv) · [Satellite exposure](cloud-exposure.csv)

### What the track metrics mean

- For measured flights, skip the first five minutes after exceeding 250 m GNSS
  height, a partial filter for launch activity. Clip to the common UTC window.
  Both sources use a five-second grid. Interpolation is only for retrospective
  analysis. Drop steps across gaps longer than ten seconds, below 250 m, outside
  5–75 m/s ground speed or with extreme altitude jumps. Require one minute of
  eligible steps. A short simulated window still contributes its available data.
- A climbing turn has at least 180° of net heading change over a centered
  25-second window, with small interruptions bridged. Count groups lasting
  at least 45 seconds, covering at least one turn and gaining at least 0.15 m/s.
  Radius is ground distance divided by turning angle. Gaps are displacement
  between climbs. Cruise loss uses non-turning segments lasting at least 30 s.
  The vertical speed autocorrelation uses adjacent five-second altitude changes.
  For climb, duration, radius, gaps, speed and loss we average flight medians.
  Negative cruise loss is possible when a glider gains height in straight flight.
- The [distribution table](distributions.csv) includes sample counts, quartiles
  and one-dimensional Wasserstein distances in each metric's units. A missing
  value indicates no qualifying segment. Early landouts and different flight
  paths affect exposure.
- The encounter event is at least one qualifying turning climb at 1.5 m/s or
  more. Brier scores compare simulated frequencies against individual observed
  windows. The fitted method averaged 0.198 over test days versus 0.223 for the
  constant mean event fraction on development days. Two independent test
  dates cannot establish reliability across seasons.
- [Satellite exposure](cloud-exposure.csv) groups non-overlapping minutes by the
  available GOES cloud flag along flown paths. The event is at least 0.5 m/s
  subsequent net height gain. A delivered satellite pixel differs from the
  pilot's forward view. Only one of 2,739 test minutes had a positive cloud flag,
  so cloud association could not be estimated reliably. We did not infer unseen
  lift from unvisited cells.

GNSS altitude and simulated local height use different datums. Ground-track
turns mix drift and pilot actions. A GNSS climb is not a compensated variometer
measurement. There is no paired airspeed, attitude, ballast or actuator record
for identifying a polar, estimating roll-delay distributions or independently
validating the simulated sensors. These comparisons cannot isolate the air mass.

## Conditional wind profiles

![Transfer-day errors and an example wind sounding](wind.png)

The [existing Tampa station archive](../../soaring_rl/envs/data/tampa-winds-2026.json)
contains wind vectors at 14 heights on 207 days. We retain the existing date
splits and exclude the three held-out flight dates from wind fitting. Each model
fits least squares on the 118 remaining training days. A simulated profile adds
one complete training-day residual to the conditional mean. This preserves
correlations across heights and fixes measured components at their anchor values.

| Known wind | Reference RMSE | Fitted RMSE | Paired 95% interval for change | 80% interval coverage |
|---|---:|---:|---:|---:|
| Surface | 5.27 | 5.44 | −0.13 to +0.49 | 76.3% |
| 750 m | 4.94 | 4.07 | −1.45 to −0.31 | 80.6% |
| 1,000 m | 4.42 | 3.86 | −1.04 to −0.06 | 81.4% |
| Surface and 1,000 m | 4.23 | 3.72 | −0.97 to −0.03 | 78.4% |

These are vector RMSEs in m/s over 57 transfer days at other positive heights.
The single-anchor reference is the simulator's logarithmic profile, treating
the lowest sounding bin as a 10 m observation. With two anchors use linear
interpolation below 1,000 m and constant wind above. The empirical 80% band is
componentwise. Confidence intervals use 5,000 paired day resamples, seed
182220008, and do not model serial dependence. The example profile is the
median-error transfer day for the surface model. These numbers measure profile
reconstruction from sounding observations, not forecast accuracy. The 750 m
model also lost on 29 development days (4.48 vs 4.17 m/s). The soundings are
from 00 UTC while the flight windows start at 18 UTC.

[Date splits](sounding-splits.json) · [Daily errors](wind-days.csv) ·
[Wind summaries](wind-summary.csv)

## Using the opt-in simulator

![Illustration of synthetic thermals under archived weather](sky.png)

```python
from soaring_rl.envs.realism import Background, RealisticSoaringEnv, Response

env = RealisticSoaringEnv(
    background=Background(at_750=(3.0, -2.0), depth_m=1500,
                          heat_w_m2=250, cloud_fraction=0.4),
    response=Response(lag_s=3.5, baro_drift_sd_m=2.0),
)
obs, info = env.reset(seed=182230000)
```

Use the same [cockpit wrapper](../../experiments/pilot_panel.py) as the flight
study when running the autonomous model. The simulator accepts station-level,
750 m and 1,000 m east/north anchors in m/s. With no anchors it resamples
complete training profiles. The optional fitted `strength_scale` defaults to
1.0. No existing profile, training configuration or package is changed.

- Wind-aligned clustered sources pulse with individual lifetimes and duty cycles.
  Columns lean according to integrated shear relative to the layer at 1 km.
  A periodic field moves with that layer. Sink rings, background subsidence
  and an optional moving convergence band provide compensating downward motion.
- A spatially coherent gust field depends on position, altitude and simulation
  time. Different pilot actions cannot advance the weather at different rates.
  Delayed cloud cues include missing sources and false positives. Varying the
  cloud mask leaves the physical atmosphere and sensor random streams unchanged.
- The existing lift-limited glider and energy exchange remain active. Both
  configurations use the shifted profile, which enables energy exchange in
  `SoaringEnv.reset` even without an explicit override. The
  `Response` parameters support sensitivity tests for drag, mass, roll-rate
  limit, variometer lag and correlated altimeter drift. The convergence band
  and tilted columns are synthetic hypotheses, not measured Florida structures.

## Reproduction

Prepare the [flight archive](../flight-archive/README.md) first. Raw tracks,
weather and working caches stay outside Git. Then run these commands from the
repository root.

```sh
uv run python experiments/realism_wind.py
uv run python experiments/realism_flights.py
uv run python experiments/realism_report.py
uv run pytest -q tests/test_realism.py
```

Launch seed = 182230000 + 100 × zero-based calendar day index in the ten-day
study + replicate index. Model and data hashes are in [frozen.json](frozen.json)
and the [manifest](manifest.json). A changed input requires a clean local cache.
The next validation needs more independent days, more aircraft-specific
measurements and tests of cues, actuator response and thermal dynamics on
the same time-aligned records.

### Energy audit

The first full-flight transfer audit identified a bookkeeping error. The
spatial gust model returned vertical air motion to the aircraft but did not
record it in the wind telemetry used by the independent energy check. The
model now records all three applied gust components. The regression test
flies a time-limited task through `AuditedFlight` with nonzero gusts and
requires a residual below 0.000001 m. The simulator equations, background
weather and pilot actions remain unchanged. All 184 simulated window records
matched byte for byte on a clean run after the correction, including the
112 used to select the multiplier. The comparison used the archived metrics
and elapsed time for each window.
