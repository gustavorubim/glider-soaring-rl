# A cross-country pilot that knows when to leave lift

Implementation review • 13 December 2026 • `bf6bf60` • `codex/generalist-pilot-review`

**Keep the current route controller and both checkpoints as controls. Start with a flight-behavior study before spending another training run.** The strongest new lead is rapid back-and-forth roll input. The most important strategic gap is choosing the *next* useful place to climb while the finish is still out of reach.

A good pilot should pass weak lift when there are better reachable options, stay in the same lift when low or facing a long gap, and depart in the right direction as soon as another turn has little value. It should also be able to gain height while tracking the course. A fixed target for the percentage of time circling rewards the wrong choice on some days.

[Experiment sequence and decision rules](PLAN.md) · [Local replay driver](replay.py) · [Published benchmark](../benchmark/latest/README.md)

## What the flights say

I reanalyzed the [9,352 published records](../benchmark/latest/flights.csv.gz), representing four profiles on 2,338 starts each. These are the release Mac runs. The Windows replays below use distinct development seeds. The environment, training runner and benchmark runner match the release's scored revision `a668eb7` in Git.

| Release sample | Completion | Cruise | What to investigate |
|---|---:|---:|---|
| Core | 227/360 | 220/360 | 53 wins unique to completion and 46 unique to cruise |
| Core finishes always at or above 300 m | 205/360 | 198/360 | Check the cost of speeding up on all starts |
| Shifted weather and tasks | 95/210 | 92/210 | Completion gets 30/30 on easy, 2/30 on combined conditions |
| Measured wind / matched log wind | 12/57 vs 23/57 | 18/57 vs 19/57 | Separate wind estimation from search and drift |
| Familiar families | 749/1,248 | 774/1,248 | The ranking changes with the task distribution |
| Stress | 15/150 | 13/150 | Keep extreme and potentially infeasible cases separate |

On the **174 shared core finishes**, cruise saved 8.1 minutes circling and 6.4 minutes elapsed on average. The seven-finish difference over all core launches is uncertain (paired p = 0.547). The two pilots differ in memory, training scenarios, objective, discount and initialization. This comparison cannot identify which change helped. See [paired results](../benchmark/latest/pairs.csv).

- **The largest opportunity is before the final glide.** Compared with the same weights unassisted, route guidance gained seven finishes, lost none and saved 15.9% elapsed time on 220 shared core finishes. Both had 133 landouts. Paired minimum altitude fell by 102 m on average. Preserve and audit this trade.
- **Gliding deserves its own analysis.** Across 227 completion finishes the median flight spent 19.0% straight on course and 26.8% in sustained turns. The median of the per-flight remainder was **51.4%**. Those medians are independent. The remainder includes short turns, corrections, deviations to clouds and useful exploration. The median absolute change in bank per second was 9.73° when calculated as each flight's total bank travel divided by duration, then taking the median across flights.
- **Weather deserves higher priority than polygon count.** Completion finished 78/119 out-and-returns, 61/102 triangles and 88/139 four-leg courses. These are descriptive groups with different weather draws. It finished just 1/30 at 0.5 thermals/km² and 6/30 in the 4 m/s surface-wind bucket. Of 133 core landouts, 35 occurred before the first turnpoint, including 14 of 29 in the sparse 0.5 bucket. Later failures matter too.
- **Avoid a hard altitude switch.** In the [earlier speed study](../speed-reserve-data/scorecard.md), early cruise gained 14 finishes but lost 26 against its incumbent. That historical controller differs from today's named `cruise` checkpoint.

## New paired replays

Twelve starts per pilot, deterministic CPU inference, independent endpoint checks and matching initial fingerprints. This small deliberately mixed sample is for diagnosis. It cannot rank the agents.

| Local measure | Completion | Cruise |
|---|---:|---:|
| Finishes / reserve finishes / landouts / timeouts | 5 / 4 / 7 / 0 | 9 / 7 / 3 / 0 |
| Sustained turning runs with zero or negative net height gain | 61/442 | 26/437 |
| Share of sustained turning seconds in those runs | 1,613/18,550 (8.7%) | 1,116/19,693 (5.7%) |
| Recorded time in route guidance, all starts | 3,391/63,049 s | 6,091/70,740 s |
| Rapid roll reversals per minute of policy control, four-flight subset | 13.4 | 12.8 |

**One profitable turn can still be one too many.** Conversely a turn that loses height can move the glider into the core or around a waypoint. The counts above group uninterrupted turns of at least 270° at ≥15° bank, matching [FlightMetrics](../../experiments/speed_eval.py). A run can span multiple circles or split one climb. Height gain includes speed changes on coupled flights. Use energy gain and paired departures to diagnose decisions.

Three cases worth watching together follow. Each uses the same initial course and weather for both pilots.

| Seed | What happened | Test to run next |
|---|---|---|
| 82131000, triangle | Both finished. Cruise circled 970 s less, finished 460 s earlier and dipped to 364 m versus 584 m. | At each shared opportunity, compare another orbit with departure and check reserve. |
| 82132000, five turnpoints | Completion gained height in all 38 sustained runs and still landed out at 94.6% progress. Cruise finished with 501 m minimum altitude. | Trace the last two reachable climbs, the turnpoint exit and the estimated height to finish. |
| 82134000, windy triangle | Completion recorded zero sustained circling and landed out at 58.3%. Cruise circled for 318 s and finished, dipping to 226 m. | Check if the first useful climb was missed, rejected or lost during centering. |

For motion, I repeated the first seed in each family. All eight replays matched the original rows on every common field. A reversal means two consecutive one-second changes in **achieved bank** of at least 10° each, in opposite directions, while PPO controlled both steps. It need not cross wings-level. Counts were 4,298 in 19,218 policy seconds and 4,959 in 23,245. Overlapping events count. Each pilot showed this pattern in all four cases. Guidance status excludes the terminal second because the vector environment auto-resets. This is a signal to investigate, with no calibrated human threshold yet.

## Implementation findings in priority order

### 1. The pilot can react quickly but has little context for a sustained turn

[Completion](../../models/cloud_map_agent_fs8/config.json) feeds eight one-second frames to an MLP. A simulated 360° turn at 24 m/s and 35° bank takes about 22 s under the [turn model](../../soaring_rl/envs/glider_dynamics.py). The oldest frame is seven seconds behind the newest. [Cruise](../../models/overnight_general_candidate/config.json) already has [filtered lift history and an estimated center](../../soaring_rl/envs/pilot_memory.py). Test that existing feature on the same parent before adding recurrence. The action is a bank target and a speed target. The aircraft permits up to 30° of roll change per second. Log desired, guided and achieved bank separately to isolate the oscillation.

### 2. Whole-route guidance only solves part of route planning

The [actor](../../soaring_rl/envs/wrappers.py#L107) sees the current bearing and distance, remaining fraction, time fraction, wind and a 7×7 cloud map with 1.5 km spacing. It lacks explicit outbound leg geometry, absolute remaining time and wind-adjusted reach to alternative lift. [Route guidance](../../soaring_rl/envs/speed_guidance.py#L43) evaluates the remaining legs at a common candidate speed using current estimated wind. When the whole glide is unaffordable, PPO chooses where to go. Give it opportunities to plan the next leg and approach turnpoints with a useful exit heading.

Guidance caches sink speeds at construction. [Reset](../../soaring_rl/envs/soaring_env.py#L304) subsequently changes mass and sometimes the polar. On seed 82132000 the cached 34 m/s sink was 1.194 m/s and the 521.29 kg aircraft returned 1.166 m/s. A fixed nominal polar may be intentional. Compare that baseline with an explicitly pilot-known loading model and an estimate from measured glide performance. Label any true-parameter control as privileged.

### 3. Reward and time horizon are entangled

[Completion's energy reward](../../soaring_rl/envs/soaring_env.py#L608) values height until the route surplus cap binds. Before the cap, a net meter adds 0.34 reward at fixed distance, against a time charge of 0.01/s. This can favor weak climbs even if a better option lies ahead. The potential uses simulator wind at 1,000 m during training. It is separate from policy observations. With γ = 0.995, direct reward weights at 10 and 30 minutes are 0.0494 and 0.000121. A critic can still propagate value. Uncorrected potential differences with that discount can change preferences.

[Cruise's mission reward](../../experiments/overnight/mission.py) already combines success, time and clearance with a telescoping potential and γ = 1. Reuse it as a control. Verify the terminal sum, compare across all starts and isolate discount from objective. A prior [clean training chain](../flight-review-data/scorecard.md) finished just 5/510 on revised dynamics. Begin with matched warm starts and preserve the parent in every comparison.

### 4. Simulator shortcuts can change what the agent learns

- [Weather and instruments](../../soaring_rl/envs/soaring_env.py#L423) use raw vertical velocity alongside the lagged vario in reference skies. Even turning off sensed lift leaves this second signal. Changing skies filter gross climb, vary mass and launch height, age lift and enable speed–height exchange. Switch features independently for causal tests.
- Reference drift follows each glider's altitude history. Two pilots can change the later position of the same thermal field. Changing skies already use a shared drift height. Align the weather clock and compare field values at fixed locations and times before interpreting exit experiments.
- [Cloud cues](../../soaring_rl/envs/clouds.py) wrap across the field. The ordinary [lift field](../../soaring_rl/envs/thermal_model.py#L342) wraps the query location but omits periodic distances to individual cores. In a 1 km synthetic box with a 2 m/s core at x=995 m, radius 150 m, y=500 m and observation altitude 40% of top, lift went from 2 to 0 m/s across x=999→1 m. [Street weather](../../soaring_rl/envs/street_field.py) already supports periodic distances. Separately the radial profile jumps from +0.271 to −0.400 m/s at that column's radius. Test how often either discontinuity is encountered.
- [Dynamics](../../soaring_rl/envs/glider_dynamics.py#L89) change both energy exchange and the default acceleration limit (2.0 versus 0.8 m/s²). The vertical integrator changes too. The packaged aircraft comparison bundles these effects. The [existing tests](../../tests/test_static_airframe.py) show how to cross acceleration with the vertical update. Constant density is used in the kernel despite the density helper. Validate the polar before adding atmospheric complexity.
- [Quick evaluation](../../experiments/run.py#L264) counts banked, climbing seconds. The benchmark counts sustained turns including sink. [Thermal use](../../experiments/thermal_use.py) groups by nearest center and its gain window can include time outside the qualifying encounter. Use one time-aligned event stream for reports and replays.

### 5. Human resemblance needs an independent reference

[Data processing](../../data.py#L165) fits ground tracks and expands the enclosing radius. A drifting ground track does not directly measure the radius of rising air. The [scripted teacher](../../experiments/pretrain_demos.py) uses threshold entry and fixed-bank turns. The original [imitation pipeline](../architecture.md) also has a climb-angle versus speed-command mismatch. Use real tracks first for evaluation at matched sampling rates. The local checkout has no WeGlide database, so no claim of human equivalence follows from this review.

The [FAA cross-country chapter](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/glider_handbook/gfh_chapter_11.pdf) and [Cochrane's discussion of uncertain lift](https://training.gliding.co.nz/wp-content/uploads/2026/01/John-Cochrane-Flying-Faster.pdf) motivate the comparison of search time, altitude and expected climb. [Reddy et al.](https://www.nature.com/articles/s41586-018-0533-0) motivate testing histories of vertical motion for centering. These are hypotheses for simulated flight. The present model has no measured wing torque, terrain-clearance model or real-flight validation.
