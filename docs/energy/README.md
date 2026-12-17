# Energy-aware thermal departure and cross-country planning

**Promote the route planner on top of Hybrid as the next research baseline.** Keep the more aggressive thermal departures and cloud detours experimental. The route planner changes when to begin the final glide and how much speed the available energy can support across the remaining legs. It uses the same network, tracker and adaptive bank response as Hybrid. The packaged default stays unchanged.

[Watch the 90.9 km circuit](course.mp4) · [Watch one thermal departure](release.mp4) · [See the next flight-computer experiments](flight-computer.md)

## Why the route planner won

Across the confirmation and extension sets, both pilots finished **192 of 324 fresh courses**, with the same 178 starts maintaining 300 m throughout. All 132 failures per pilot were landouts. Every individual finish and reserve flag matched. Route plan was faster on **181 shared finishes**, slower on four and unchanged on seven. Mean paired time fell by **2.74%** (95% interval 2.34–3.19% faster). That was 150 seconds per shared course on average, with 140 fewer seconds circling. Mean course speed rose by 1.56 km/h.

| Matched set | Starts | Shared finishes | Reserve finishes each | Mean time change | Circling change | Arrival change |
|---|---:|---:|---:|---:|---:|---:|
| Development | 120 | 66 | 63 | −2.85% | −2.47 min | −58 m |
| Initial confirmation | 120 | 73 | 65 | −2.36% | −2.54 min | −61 m |
| Extra validation | 204 | 119 | 113 | −2.98% | −2.20 min | −63 m |

**The trade-off is height.** On the 192 fresh shared finishes Route plan arrived 62.6 m lower on average. The lowest point of a reserve-qualified route flight was 303.5 m, close to the simulator threshold. No new reserve failure appeared, but there is less room for unmodeled sink or wind error. The route planner did not rescue new courses. Its benefit was quicker finishes and less circling. The extra validation followed the initial tie in binary outcomes. It adds evidence on the same simulated distribution. It does not validate real flight use.

The [pooled check](route-validation.csv) covers 162 fresh starts in each weather panel. Zero adverse changes gives a one-sided 95% upper bound of 1.83% on a loss per start for each endpoint within each panel, under the independence assumption below. The improvement in time replicated in changing weather (−3.22%) and shifted weather (−1.89%). The 204 extra cases alone support the timing improvement but are too few per weather panel for that same 2% rare-loss check.

## Five-way comparison

![All five controls on development and confirmation tasks](scorecard.png)

Combined ranked first on mean deadline fraction in development (0.695 vs Hybrid 0.736). In confirmation it again had a favorable score (0.694 vs 0.713), but physical completion and reserve were the decision criteria. Of 120 confirmation starts, the standalone departure rule and Combined each rescued 11 courses and lost 15 relative to Hybrid. Cloud detours rescued eight and lost 15. The large time savings in those rows apply only to the 58 courses that each also finished with Hybrid.

| Confirmation controller | Landouts | Timeouts | Mean seconds below 300 m | Rapid reversals/min | Speed change on shared finishes |
|---|---:|---:|---:|---:|---:|
| Hybrid | 47 | 0 | 132.1 | 3.55 | — |
| Departure | 50 | 1 | 132.9 | 2.72 | +6.41 km/h |
| Route plan | 47 | 0 | 132.1 | 3.27 | +1.24 km/h |
| Combined | 50 | 1 | 132.9 | 2.54 | +7.45 km/h |
| Cloud detour | 54 | 0 | 146.6 | 2.57 | +9.00 km/h |

None completed any of the ten narrow-weather confirmation starts. Cloud detours reduced many-turnpoint losses relative to Combined but hurt sparse performance, with 6/20 sparse finishes vs 8 for Hybrid and 9 for Combined. Weak visible cues are a poor basis for leaving a climb without a reliable estimate of conditions on arrival.

### What it looks like

![Three pilots on the same three-turnpoint course](course.png)

On seed 96150025, Hybrid took 2 h 12 min 47 s. Route plan finished 4 min 57 s sooner, arriving at 492 m vs 761 m. Combined finished in 1 h 35 min 03 s, a striking result for that route. On [this sparse course](loss.png), one departure command preceded a landout for Combined where Hybrid and Route plan finished. [This windy case](gain.png) shows a rescue.

The [replay manifest](cases.json) records the selection. The full circuit is closest to median Hybrid time among non-easy, multi-turnpoint courses finished by all three displayed pilots with route intervention. The [120-second close-up](release.mp4) starts 35 s before the median-timed eligible first release, where a direct exit and a cloud diversion begin on the same step. It shows simulated thermal positions to the viewer only. Gain and loss examples use the closest-to-median winning time in each group. The [route time example](route-fast.png) uses the median time change on faster shared finishes.

![First intervention and energy trade-off](first-decisions.png)

The [first-intervention comparison](first-decisions.csv) matches each pilot against Hybrid immediately before their paths can diverge. Two minutes later the typical Departure flight was 2.48 km ahead but had 81 m less energy height. Route plan spent even more height but explicitly budgeted for reaching the finish. Those groups start in different situations, so the comparison is descriptive. **The next learning target is the cost of one more orbit**, including the probability of finding usable lift before the reserve runs out. See the [advisory agent research plan](flight-computer.md).

## What the pilots know

All five versions use the same packaged Completion network and the [Hybrid](../train-flight/README.md) tracker and adaptive bank response. Physics, control frequency (1 Hz), task deadlines and observations stay fixed. Existing whole-route guidance always takes priority. The [new controls](../../experiments/energy_control.py) only replace a pilot command when their own conditions hold. The tracker and bank memory reset at a guidance handoff.

| Version | Change from Hybrid |
|---|---|
| Hybrid | Unmodified controller from 684131b |
| Departure | Break out of an established turn if its recent climb rate has fallen and the next stretch appears affordable |
| Route plan | Price the remaining course in the estimated wind and start a glide when the full route fits the available energy |
| Combined | Route plan first, departure rule when a full glide is still out of reach |
| Cloud detour | Combined plus an optional diversion toward an attractive nearby patch on the same noisy cloud map the pilot sees |

**Departure logic.** Energy height is indicated altitude plus the difference in kinetic energy from 24 m/s expressed as height. The pilot needs at least 270° net heading change over 25 s, ≥980 m indicated altitude and a projected 570 m reserve over the next 12 km or the current leg. If the waypoint is closer than 12 km it also prices up to 4 km outbound and a 35 m turn allowance. This local test cannot guarantee that the next climb exists. The climb threshold rises with altitude from 0.18 to 0.63 m/s. The pilot requires the recent gain rate to fall below that threshold and either below 0.10 m/s or below 67% of its recent peak. An exit commands 28 m/s toward the waypoint for up to 55 s. The command can end for low height, a waypoint, strong lift late in the glide or full-route guidance.

**Route plan.** Every five seconds while eligible, and at waypoint changes, estimate the cost of all remaining legs. For each later leg reserve the cheapest achievable height loss at candidate speeds from 24 through 34 m/s, adjusted for headwind and crosswind, plus 28 m per turn. Choose the fastest affordable speed on the current leg after pricing acceleration. The model uses an extra 0.065 m/s of sink and 0.5 m/s less groundspeed. It budgets 425 m on entry and 385 m while active. These are simulator settings. The stock conservative guidance can still take over at any time. Wind is held constant across projected legs, so the calculation can be wrong.

**Cloud detour.** At a departure the pilot can rank cells roughly 1.9–6.5 km away. It charges for cross-track detour and glide height and requires an estimated 630 m reserve. A selected target lasts up to 95 s. No controller receives exact thermal centers, future weather or the simulator's truth labels for clouds. Cloud strength predictions can be wrong.

## Controlled departure trials

![Average progression and energy on otherwise matched short trials](drills.png)

The [336 short flights](drills.csv) cover 24 approaches per condition and pilot. The long-leg set compares Hybrid and Departure. Marginal and ample final glides also include Route plan and Combined. The cloud diversion adds no information here because the simulated core is unmarked. Each launch faces a 180 m radius column 250 m ahead with an initial nominal peak of 2.4 m/s. The fading treatment reduces it to 0.95 m/s from seconds 100–160. We checked the entire first 100 s of each steady/fading pair for equality. There are three lateral offsets and two wind settings, with four noise and aircraft draws each.

- **Fading lift at 1,100 m.** The departure rule regained outbound alignment a median **45 seconds earlier** across 19 shared captures. At six minutes it averaged 1.30 km farther down the course and 47 m less energy across all 24 starts.
- **Fading lift at 800 m.** No releases triggered. Both pilots captured and exited on all 24 starts with identical timings.
- **Steady lift at 1,100 m.** Two early interventions occurred in steady lift. Captures fell from 21 to 19. Choosing an exit from a short trend can confuse a poor turn with a fading thermal.
- **Marginal glide.** With 1,125 m and a 13.5 km outbound leg, Route plan retained all 16 Hybrid captures and aligned a median 64.5 s earlier on those starts. Combined captured just eight. On the ample glide (1,500 m, 9.5 km outbound), existing guidance took over after one second in every flight.

Capture requires 30 m net energy gain above launch and 270° of net turning within the preceding 30 s, together by 120 s. Departure requires ten consecutive seconds within 20° of the outbound heading with bank below 15° after capture. The trials last six minutes, so progress alone cannot establish that the pilot could finish. [Drill averages](drill-summary.csv) include every approach. Paired departure times condition on both pilots capturing.

## Scoring and reproducibility

The [course manifest](manifest.json) fixed all variants and starts before scoring. Development reused 118 of the prior Hybrid telemetry archives after checking the simulator, network and runtime. The other two were flown again and reproduced every stored array. The initial confirmation set was all new. Each set contains 60 changing and 60 shifted starts with ten per family. Changing includes ordinary, sparse, wind, easy, many-turnpoint and long tasks. Shifted includes ordinary, sparse, wind, narrow, many-turnpoint and combined tasks. The later [extension](extension/manifest.json) tests just Hybrid and Route plan on 17 fresh starts per family and panel. Each set is reported separately. All runs used local CPU workers with one Torch thread each. No policy weights changed.

The independent audit checks task order, deadlines, altitude, energy and maneuver limits. The terminal simulator reset initially cleared controller labels before export. The original position, request, achieved control and outcome arrays were intact. The corrected logger snapshots the labels before reset. The [replay runner](../../experiments/energy_replay.py) passes recorded network requests through the controllers, guidance, physics and audit again. It requires exact equality of every original populated array before scoring, including the full trajectory. [Development verification](development-replay.json) and [confirmation verification](confirmation-replay.json) identify the two logger revisions. The extension used the corrected logger from the start.

A reserve finish maintains at least 300 m throughout. Deadline fraction is elapsed time divided by the course limit with failures charged a full deadline. Lower is better. Speed, time and circling comparisons use only shared finishes. Percentage changes average individual paired ratios. Circling counts the union of 35 s windows with ≥270° net heading change. We also report 25 s, 45 s and uninterrupted bank-based estimates. A local return is a pair of consecutive sustained turns separated by 15–120 s with estimated wind-corrected centers within 450 m. It cannot prove the pilot returned to the same thermal. Reversals count adjacent opposing bank changes of at least 10° outside stock guidance. New planner commands count toward that rate.

Course intervals use 20,000 paired bootstrap draws within panel and family. Each start gets one vote. The development ranking uses all-start deadline fraction. Promotion requires a replicated reduction in shared time and circling, both confirmation panels' paired 95% lower bounds above −2 percentage points for finishes and reserve, and scrutiny of family outcomes and motion. Comparisons across several alternatives are exploratory. Bootstrap intervals on unchanged binary outcomes collapse to zero. For those cases we separately check the chance of an adverse change with a one-sided 95% zero-event bound, 1 − 0.05^(1/n), conditional on independent starts in this simulated mix. This is an individual endpoint check, not a simultaneous guarantee across weather types.

## Data and commands

The study contains 1,608 scored course records (about 2,439 simulated hours), including 118 reused development records, plus 336 isolated drills. Replays do not add observations. The individual tables are available for [development](development/flights.csv), [confirmation](confirmation/flights.csv) and [extra validation](extension/flights.csv). See also the [confirmation comparisons](confirmation/paired.csv) and [weather families](confirmation/families.csv).

On a clean checkout run `uv sync --dev`, then the commands below. Use `--rebuild` on the study command to disable reuse of an earlier Hybrid archive. The first study run used the logger from commit `0852f6e`. Reproduction from clean directories on the corrected revision captures metadata immediately and still verifies the replays. Use the generated report tables for inspection without the large ignored simulation archives.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
uv run python experiments/energy_study.py --jobs 22
uv run python experiments/energy_drills.py
uv run python experiments/energy_replay.py --stage development --jobs 5
uv run python experiments/energy_replay.py --stage confirmation --jobs 16
uv run python experiments/energy_scores.py
uv run python experiments/energy_extension.py --jobs 17
uv run python experiments/energy_validation.py
uv run python experiments/energy_visuals.py
uv run python experiments/energy_drill_plot.py
uv run python experiments/energy_events.py
uv run python experiments/fly_energy.py --level night:many --sky changing --seed 96150025
```

The last command runs the opt-in route pilot on the featured demonstration. Add `--compare` for all five controllers. The route demonstration matched every array of the scored trace.
