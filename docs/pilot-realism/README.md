# A flight partner trained on what the pilot can know

> The [roadmap](../roadmap.md) now sets the order of work. Use this page for its input and replay designs.

**First milestone: reproduce one complete flight from time-stamped cockpit data, then
test whether seeing MacCready improves decisions.** Make the simulator, historical
replayer and future XCSoar reader supply the same observations. Keep the current
autonomous pilot frozen as a reference. Train and score in simulation first. A
research display would be advisory only. This plan does not qualify an aircraft
system or authorize using it for navigation or separation.

[Data and replay design](replay.md) · [Input inventory](signals.csv) · [Training and acceptance](experiments.md)

## Why start here?

The [packaged model](../../models/autonomous_pilot/run.json) sees eight one-second
frames. It uses 63 of 88 slots, including a synthetic 7 × 7 cloud picture. An
instrument stream alone cannot reproduce that picture. It also assumes bank,
heading, turn rate, a declared task and clean task transitions. Remove or model
each assumption before judging real-world transfer. Merely enabling the remaining
25 slots changes the information budget without solving this mismatch.

The existing [calculators](../../experiments/pilot_inputs.py) already provide
freshness, a filtered variometer, wind smoothing, thermal centering, expected
climb, speed-to-fly and glide margins. The performance block learns a climb average
from recent turns. Its glide calculation assumes a fixed 24 m/s, a 150 m margin
and a single wind. It does not read an actual pilot setting or reproduce the XCSoar
solver. The [previous input screen](../autonomous/README.md) recorded 17 finishes
with all groups against 19 with none. That small screen cannot isolate which cue
helped. Reuse the components as controls.

## What the pilot would see

One primary suggestion and at most one alternative, expressed as a **short plan**
with an observable reason, confidence, expiry and a trigger to reconsider. Show
expected time and arrival-height ranges for both. Make “insufficient information”
a normal result. A simulated example might compare continuing the current circle
with following the next leg, explain that recent climb has weakened and show
how uncertain the next climb is. Recompute from the aircraft's actual path every
cycle, even when the pilot ignores a suggestion. Avoid streaming raw bank commands
to the display. Never change MC, the task, the aircraft or the pilot's settings.

| Mode | Pilot-facing output to evaluate | Evidence the policy needs |
|---|---|---|
| Cruise | Heading corridor, speed band, reason to deviate | Wind uncertainty, aircraft polar, task, forecast age, visual or reported lift |
| Circle | Continue, shift the circle, or consider departure | Lift over complete turns, uncertainty of core drift, height reserve, next leg |
| Plan | Direct and alternative corridors, upside and downside | Time-stamped weather, remaining distance, feasible alternatives, task rules |
| Degraded | Name missing inputs, suppress dependent outputs | Source age, coverage, disagreements, integrity flags |

Use a separate deterministic checker to suppress infeasible suggestions in
simulation. No checker may silently steer the scored autonomous agent. Measure the
agent's raw violations and display abstentions separately. Treat terrain, landable
alternatives, airspace, traffic and aircraft limits independently of predicted lift.
A performance model cannot establish clearance. Keep traffic alerts and established
flight instruments independent and unmodified. Never count propulsion or predicted
lift as guaranteed height. No field use is part of these milestones.

## Build order and deliverables

| Order | Deliverable | Exit test |
|---|---|---|
| 1 | Read-only capture adapter, units and time contract, recorded fixture plus synthetic fault trace | Golden vectors match in streaming and replay. Unknown inputs stay unknown. Changing any future packet leaves earlier vectors identical. |
| 2 | Explicit manual and automatic MC, thermal assistant, causal wind and final-glide estimates behind feature flags | Compare a grid of polar, wind, ballast, bug and MC cases to the pinned XCSoar build. Record residuals, masks and failure cases. |
| 3 | Small Florida flight-day archive and weather cache, with time of availability | Publish coverage and missingness by day and channel. Demonstrate a delayed satellite frame and a forecast revision cannot leak backward. |
| 4 | Calibrated aircraft, sensors and atmosphere plus held-out replay validation | Match held-out distributions for climb duration, cruise loss, turning radius, wind drift, outages and encounter spacing by regime. Document remaining errors. |
| 5 | Supervised pretraining, autonomous RL and matched feature studies | Freeze validation choice. Confirm task performance, reserves and calibration across unseen weather and unseen days. |
| 6 | Local flight-computer sidecar, simulator shadow run and delayed-follower trials | Reproduce logged recommendations, suppress stale advice and demonstrate benefit with human response delays before a simulator pilot study. |

## First pull request

1. Add a versioned event envelope and two producers beside
   [PilotPanel](../../experiments/pilot_panel.py). One wraps synthetic measurements,
   the other parses recorded events. Keep the old schema and default weights intact.
2. Record a short **simulator** session with the intended XCSoar version. Capture
   a turn, a manual MC change, auto mode, a sensor dropout and recovery. Save
   sanitized input events and expected vectors, task, polar and software versions.
   Verify actual availability before assuming a particular LX device feed.
3. Reproduce the current calculator and a separate setting-aware calculator on the
   same trace. Make their outputs inspectable in physical units. Keep action
   guidance off. Test masks, source ages, wind convention, time rewind, duplicate
   packets, wrong datum, episode reset and reconnect.
4. Run the matched input screen in [the test plan](experiments.md). Only expand
   data acquisition and model width after the replay contract passes.

The first useful artifact is a replay timeline that answers **what did we know,
when did we know it, and what decision changed?** That makes it possible to diagnose
poor sensing, a bad weather model and a bad decision separately.
