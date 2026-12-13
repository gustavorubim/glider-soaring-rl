# Experiment plan for a more general cross-country pilot

[Implementation review and evidence](README.md) · [Current release](../benchmark/latest/README.md)

**First decision:** Can we make the pilot visibly steadier while maintaining completion and reserve in weak lift? **Next decision:** When should it pass, join, center or leave a climb? Keep the existing checkpoint available throughout. Every study gets a new `codex/` branch from a recorded base. No experiments or direct edits on `main`. The names and budgets below are proposals.

## 1. Establish a flight record and test smoother control

**Branches** — `codex/flight-events`, then `codex/roll-response` from the approved instrumentation revision.

1. Record one row per second with pre-action cockpit values, raw PPO command, guidance state, applied command, achieved bank and speed, heading, position, altitude, waypoint, predicted arrival height, estimated lift, wind and clock. Keep simulator truth in separate diagnostic columns. Save the terminal state before vector reset. Record pilot and weather fingerprints.
2. Label straight cruise, purposeful deviation, exploration, sustained circling, waypoint turns and final glide. Keep an unclassified category. Log entry, first full turn, best rolling climb, center corrections, last full turn, departure, re-entry and the next usable lift. A turn run and a thermal encounter get different IDs. Reconcile times with the independent scorer.
3. Unit-test a straight glide, a sinking spiral, interrupted circles, a waypoint reversal, a drifting thermal across a boundary and a noisy false cue. Replay with logging on and off. Identical commands and outcomes are required.
4. Freeze both pilots. Compare unchanged control with a bank-target filter and, separately, a two-second command hold while keeping physics and observations at 1 Hz. Apply only during PPO control and reset at handoff. Track roll reversals per minute, roll travel, time at actuator limits, narrow-core capture and glide efficiency. Inspect the response to an isolated lift encounter. If smoothing creates a delay that loses climbs, train a smooth controller with the actual response in the loop.
5. Review synchronized overhead tracks, altitude, net energy gain, commanded and achieved bank, and the next waypoint. Sample a typical success, a new win, a new loss and a low recovery by rules fixed before plotting. Include 82131000, 82132000 and 82134000 for debugging only.

**First screening set** — 120 new shared starts per profile and treatment, 20 each in ordinary, sparse, windy, narrow, many-turnpoint and combined skies. Balance out-and-returns, triangles, three-intermediate-point circuits and longer polygons where supported. Three treatments × two pilots × 120 starts = 720 flights. First run a 12-start smoke test. A promising filter reduces reversals by at least 25% without a clear loss of captures, reserve or finishes. This is a screening target, pending human comparison.

## 2. Make paired weather and flight physics credible

**Branches** — `codex/shared-weather` and `codex/energy-response`, evaluated separately with the same fixed policies.

- Give thermals a common simulation clock independent of either flight path. Use separate random streams for field layout, weather evolution, cue generation, and instrument noise. Test two different action histories at identical probe locations and times. A shared start hash alone cannot establish later equality.
- Run a periodic-distance boundary test for lift, cloud cues and diagnostic nearest-core matching. Compare abrupt and smoothed sink rings at matched integrated upward and downward flux. Measure plane-average lift by height and the frequency of boundary encounters before changing defaults.
- Cross height–speed coupling on/off with the speed response limit at 0.8/2.0 m/s². Hold vertical integration constant in a separate check. Run still-air speed cycles, steady glides, bank sweeps, mirrored crosswinds, acceleration and deceleration. Check the energy residual and lift envelope every second. Compare 1 s, 0.5 s and 0.25 s physics with the same command clock and time-scaled sensor noise.
- Independently vary raw versus lagged gross climb, noisy wind, altimeter bias, mass and nominal versus estimated polar. For a genuine no-lift-instrument control, also check climb and altitude-derived information. A nominal polar is a useful control when true loading is hidden.
- Preserve versioned legacy panels. Rescore every baseline on any new primary environment before comparing training methods. Keep the same frozen weather generator throughout a study.

## 3. Learn when another circle is worth the time

**Branch** — `codex/thermal-decisions`. Begin with the existing policies and a simple interpretable rule as a comparator.

**Build small tests with opposing correct choices.** Hold the current climb constant and change one factor at a time.

| Scenario pair | Behavior to look for |
|---|---|
| High with reachable good cues vs low with a long gap | Pass weak lift more often in the first case and protect a viable climb in the second |
| Steady core vs decaying core at the same altitude | Leave the fading core earlier when alternatives exist |
| Straight lift band vs isolated narrow column | Gain height along the course in the band and center only when circling pays |
| Cloud ahead vs displaced, false or absent cue | Adapt to evidence and abandon a failed search |
| Tailwind return vs headwind after a turnpoint | Change the departure altitude or route according to the next leg |
| Sufficient final glide vs marginal arrival | Roll out promptly with margin and preserve an alternate climb when marginal |
| No usable lift over an unreachable task | Avoid fruitless circling, report loss of feasibility separately and retain the failed start |

**Measure the cost of staying and leaving.** At sampled entry and completed-orbit decisions, save the full state, stacked observations, controller flags and random streams. Require a no-change replay to match exactly. Compare continuing the pilot, departing toward a chosen reachable target, and attempting one more turn before resuming the same pilot. Match exit heading when practical and charge the full time to roll out. Use paired future weather draws and run to the endpoint. Report changes in completion, reserve, time, energy and fallback access. A decision can be inconclusive. Cluster repeated decisions by launch.

A turn is plausibly avoidable when departure yields equivalent completion and clearance and saves time across plausible futures. A skipped climb is costly when taking it recovers otherwise lost finishes. Simulator truth can help diagnose an opportunity after the flight. The deployed pilot must never read future weather, true core positions or hidden cue labels.

**Human reference.** If usable tracks are available, hold out pilots, days and sites. Separate launch, engine use, local training and landing patterns from comparable cross-country legs. Resample simulated GPS to the same cadence and use the same detector. Compare glide-run duration, course deviation, turn rate, time to center, climb decay before exit, altitude at departure and re-entry rates, grouped by conditions and task length. GPS course alone cannot validate second-by-second bank commands. Use instrumented telemetry for that. Include mixed, unlabeled replay pairs for blinded ratings of steadiness and decision quality.

## 4. Give the agent a reason to look beyond the current waypoint

**Branch** — `codex/route-lookahead`. Begin with a transparent planner that can be disabled.

- Compare current guidance, then add only outbound bearing, leg length, absolute time left and estimated headwind on the next leg. Next add a shortlist of reachable cloud or search areas with uncertainty, detour cost, arrival reserve and fallback options. Include direct-to-waypoint and straight-through-lift options.
- Every 15–30 seconds or on significant evidence, compare predicted time to advance plus expected time to recover lost height. Charge turn and search time. Penalize running out of reachable options, especially when low. Use a persistence threshold to avoid changing targets repeatedly. Keep one-second local controls and current route guidance for affordable final glides.
- Compare with a simple speed-to-fly baseline using recent achievable climb, altitude and wind. Test the same first leg with opposite second legs, reversed order, rotated and reflected worlds, acute turns, and 4–6 intermediate points. Add open courses explicitly because the current generator closes at the start.
- Audit heading at cylinder exit, detour distance, unproductive searches, arrival-height error and first moment a confident final glide became possible. Remove each new input separately to verify it contributes.

## 5. Train only after diagnosing the bottleneck

**Branches** — `codex/lift-memory`, `codex/mission-objective`, `codex/weather-curriculum`. Use a new integration branch for combinations that work independently.

1. Start with the eight-frame parent and a matched continued-training control. Add existing `PilotMemory` with new input weights zeroed. Verify identical initial actions. Compare a longer history or recurrent model only if memory still fails on full-turn tests.
2. At fixed discount, compare existing capped shaping with discount-consistent shaping and a terminal mission payoff. Separately compare γ = 0.995, 0.9985 and 1 with the same objective. Check potential telescoping, terminal values and critic stability. Use identical critic initialization across compared arms. Keep physical finishes and reserve ahead of time. Test a small control-change cost only if needed. A blanket circling cost can encourage skipping necessary lift.
3. Compare a fixed scenario mix with hard-case sampling that retains easy and ordinary flights. Include recovery launches, weak-to-strong transitions, dry gaps, lift streets, wind shear, broken cues and changing climb strength. Vary correlated weather regimes together and reserve unseen combinations, weather days and route families. Training on thermal skies alone cannot establish generalization to ridge, wave, terrain or real aircraft.
4. If the simple planner beats flat PPO, test a learned high-level choice among glide, explore, center and depart over the same local controller. Compare against the transparent planner and end-to-end PPO on equal simulation budgets. Keep this more complex design only if it improves decisions on new skies.

**Initial budget proposal** — 250k transitions per arm for screening, three optimizer seeds, fixed checkpoint windows, one Torch thread per worker. Two arms cost 1.5M transitions. Expand promising arms to at least five seeds and a longer horizon before selecting a release. Log actual transitions, launch distribution, failed runs and compute. Stop a study if both controls collapse or the primary metric cannot distinguish the proposed effect at the available sample size.

## How to decide whether to promote

- Separate demonstrations, optimization, debugging, checkpoint selection, confirmation and final qualification. Check all manifests for collisions before assigning seeds. Split by weather day and course family as well as seed. Use existing published panels for regression tracking. Lock a fresh qualification set before training and open it only after the candidate is frozen.
- Record Git revision, source and checkpoint hashes, full dependency versions, CPU and thread settings, scenario generator and seed manifest. Rerun both controls on the same machine. Keep raw outputs under ignored `experiments/results/`. Log each study, including unsuccessful arms, in [EXPERIMENTS.md](../../experiments/EXPERIMENTS.md).
- Report all-start finishes, finishes continuously ≥300 m, landouts, timeouts, seconds below 300 m, and time fraction with failures charged a full deadline. Show both task-weighted and equally weighted family averages, worst family and paired wins/losses. Report time, circling and useful glide behavior on common finishes separately. The 300 m threshold is a simulator metric.
- Use paired 95% intervals, grouped by scenario and weather day for siblings. Show optimizer-seed variability separately. Estimate the required confirmation sample from discordant outcomes in development. Small screening panels cannot establish equivalence.
- Proposed release rule for a behavior improvement: lower bounds for changes in both completion and reserve finishes above −2 percentage points on ordinary and shifted panels, plus a replicated improvement in the predeclared behavior target. For a generalization claim, also require a positive lower bound on the primary unseen-weather completion change. Investigate any material sparse, windy or multi-turnpoint regression before promotion. If uncertainty is too wide, keep the checkpoint experimental. Unreachable negative controls remain in the report.

**First deliverable** — a paired flight report with verified mode labels, control traces and a decision on whether to pursue smoothing, thermal selection or both. No change to the default agent until the evidence supports it.
