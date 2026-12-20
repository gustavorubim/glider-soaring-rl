# December 18–20, 2026 · Final decision

**Keep Core for simulated cockpit flying.** The programme stopped on December 20
before independent confirmation. The planned test dates stayed sealed. All 16
experimental pilot slots were used. No new weights were promoted. Predictive
remains an optional simulated camera comparison.

## What shipped

The [packaged pilot](../../../models/world/README.md) uses the unchanged seed 4
Core checkpoint, thermal finder and lift estimator. The [lock](../../../models/world/core-lock.json)
records the SHA-256 digests and settings. Plans run every ten seconds with
the existing field guard. [Navigation](navigation.md) uses GPS for waypoint
and terrain queries, with physical task credit tracked separately. Reusing a
simulation slot now discards the launch placeholder from the finder's history.
Earlier scores belong to their original simulator revisions.

## Evidence behind the decision

The main development comparison repeated 4,096 starts over five training seeds
and two gust settings on 65 region-days. Core finished 78.06% and Sampled Masked
78.59%. The paired gain of 0.525 percentage points barely cleared the 0.5-point
screen. The 97.5% interval ran from −0.026 to +1.039 points.

With fresh launch groups the gain was 0.410 points (−0.218 to +1.031).
On a second task list sharing those dates the margin was +0.36 in normal air
and −0.30 in stronger gusts. Neither result established a reliable improvement.
The weather-informed GapFlight variant lost 0.40–0.44 km/h on shared finishes
against Core and gained only 0.19 completion points (−0.52 to +0.86).

[Results by weather](weather-comparison-20261220.png) · [Batch sensitivity](slotcheck.png) ·
[Second task list and simulated outages](windowcard.png)

## Offline weather tools

Open the [Florida forecast replay](forecast-replay.html) locally. It shows the
July 29, 2025 historical example. Postflight observations are separate from forecast
layers. Unknown cells do not imply an absence of lift.

The [issued grid](skyfields.md), [route calculations](skyroutes.md),
[cached briefing](fieldpacket.md) and cloud forecast models live in
`experiments/world_dec23_*.py`. Cloud calibration reduced 24-minute Brier error
from 0.13392 to 0.12466 on ten reused days with modeled receipt. These offline
tools do not feed Core. No live in-flight service or flight benefit was verified.

The study archive remains on the local research branches. The release excludes
dispatchers, temporary workspaces, raw data and experimental checkpoints.

## Original plan (archived)

The following plan and its [parallel execution notes](parallel.md) describe the
work proposed at `7071c09`. The scheduled December 23 finish was cancelled.

**The question to answer by the 23rd** is whether the agent can finish more tasks with
height in hand, particularly on weak and windy days, while flying a course a person could
reasonably follow. We should also learn which simulated cues are too generous. A documented
simulator defect or a convincing explanation of why an intervention failed is a useful result.

[Experiment rules, branches, scoring and shutdown](protocol.md) · [Project roadmap](../../roadmap.md)

**December 18 addition** · [Onboard atmospheric prediction and blind historical replay](atmosphere.md).
Test whether delivered satellite data and local instruments can improve the existing lift map.
This takes priority over extra camera variants and optional combinations.

## Why this order

| Evidence in the repository | What it suggests we should test |
|---|---|
| In the [latest comparison](../trust/README.md), Core finished 77.25% overall, 68.53% in weak air and 65.49% in wind. It finished 85.98% on the preflight subset. | Follow the last few decisions before a low finish. Keep difficult starts in the score and report the forecast-selected subset alongside them. |
| The [flight calibration](../calibration.md) found simulated climbs lasted 15–35% too long. The [audit](../audit.md) identified shared cloud and lift generation. | Check climb duration, gust response, and the information carried by forecasts and cloud cues before making the pilot more dependent on them. |
| An [earlier departure rule](../thermal/README.md) gained speed at the cost of completions. The [learned finder](../sensing/README.md) improved centring, but an extra correction on its frozen features did little. | Train for net height gained after entering lift. Make leaving conditional on the cost of reaching another climb. |
| [Confidence](../trust/README.md) declined one in five detours and led Predictive by 0.17 points, with an interval from −0.19 to +0.50. [Mixed errors](../routes/README.md) removed most of the camera benefit. | Test whether the model knows which turns to decline. Then let PPO learn from uncertainty while the control gets the same extra training. |

## What a pilot is allowed to know

Give the agent the declared task, glider configuration, known field locations, GPS, air
data, altitude, bank, instrument-derived total energy and netto, estimated wind, past climbs
and weather issued and received by decision time. A forecast may look ahead. A later forecast
run cannot appear early. A map based on delayed satellite observations must carry its real
age. In a link outage the last report gets older. A missing feed cannot silently become
fresh or perfect. An onboard estimate must be reproducible from those observations.

A separate optional experiment may use the same noisy, delayed forward detections as
Predictive. The camera is a research proxy for a pilot's view. The default must fly without
it. No actor, finder, action filter or shared controller may read actual thermal locations,
true lift or wind, future measurements, hidden weather classes, simulator random seeds or
degradation settings. Keep privileged labels, critics and diagnostics outside the pilot.
Test that boundary on every branch. Keep the shared field-diversion logic and count its
interventions separately.

## Programme

Each day starts at 08:00 Eastern. The windows are ceilings. Once a result settles a
question, move to the next eligible experiment. Protect the final 24 hours.

| Window | Research question | Work and decision |
|---|---|---|
| **Dec 19 → 20** | Can we trust the world and identify where flights fail? | Reproduce both references, audit the inputs, replay instrument and link faults, measure climb behaviour, and classify failures. Run the inexpensive detour controls. Choose which flying skill to tackle first from the measured losses. |
| **Dec 20 → 21** | Can the pilot conserve altitude in weak air and wind? | Train the two highest-priority cockpit experiments below, each against equal extra training. Check complete flights, including strong days. Keep the simplest improvement that survives the checks. |
| **Dec 21 → 22** | Does learning from uncertainty help? Do improvements work together? | Run paired PPO continuations and one evidence-driven follow-up. Combine at most two independently useful changes. Repeat the strongest validation results and freeze at most one candidate per profile by 08:00 on the 22nd. |
| **Dec 22 → 23** | Does it generalize? | Score locked pilots once on new weather dates. Run the challenge panels, inspect failures, verify replays and tests, and deliver a decision by 08:00. Keep time for recovery. Only reporting and verification in the final four hours. |

### Day 1 · Make the simulation earn our trust

1. **Reproduce and audit.** Run the existing physics and input tests. Scramble hidden
   variables after sensor delivery and check identical commands. Test sensor resets, stale
   frames, dropped reports, and independence of aircraft and sensor random streams.
   Check variometer response on reciprocal headings and during speed changes.
2. **Measure the realism gap.** Segment new simulated flights with the same five-second
   method as the existing aggregate calibration. Compare climb duration, metres gained,
   radius, glide speed and circling fraction. Compare gust and netto response across headings
   and bank angles. If suitably licensed high-rate data are absent, label gust magnitude
   unverified. Do not infer it from GPS tracks or fit away the contest-pilot selection bias.
3. **Find the expensive decisions.** On training and validation flights, examine the last
   five minutes before the first 300 m crossing and matched successful legs. Separately count
   missed usable lift, poor centring after entry, departures followed by a low point, and
   sink or headwind losses between climbs. Use hidden lift only to label these events after
   flight. Check the most frequent patterns with short paired continuations from the same
   training states. Record ambiguous cases. Frequency alone cannot establish a cause.
4. **Resolve the detour question.** Compare Predictive and Confidence with a rule declining
   detections older than 30 seconds and a random veto matched to Confidence's rejection rate
   on training data. If the simple controls tie Confidence, take the simpler control into
   the next test. Spend remaining time on cockpit performance.

### Day 2 · Improve the skill that costs the most height

Rank these by how often the failure occurred and how much reserve the paired continuations
could recover. Start with the first two causes with credible evidence. Use the third if
time permits. Keep the others unchanged for each comparison.

| Experiment | Change | How we will know why it worked |
|---|---|---|
| **Finding and centring lift** | Train a small finder end to end on net height gained over the next 90 seconds. Use the same instrument history on generated and training large-eddy skies. Compare with the existing finder and an equal-budget fit on generated skies alone. | Measure time to a sustained climb, height gained in the first 90 seconds, failed entries and bank reversals. Check the held-out large-eddy library separately. |
| **Leaving a weak climb** | Train an auxiliary predictor for the chance of reaching the next sustained climb or finishing before losing the reserve. Use only past readings, current energy, wind and forecasts at inference. Compare PPO with and without that signal. | Count low points after departure, unnecessary re-entries, time spent in weak circles and premature exits. A faster pilot losing too many finishes fails. |
| **Managing wind and reserve** | Add estimated headwind, glide margin uncertainty and time since a useful climb to a compact risk estimate. Train with additional weak and windy trajectories. Separate the effects of sampling and new information. | Check reserve, field interventions, missed fields and progress into wind. Report ordinary and strong days to catch a pilot that becomes too conservative. |

### Day 3 · Let the RL policy use the evidence

The last study froze the RL pilot. Here the actor and critic can learn. Continue the paired
Core parents with identical PPO budgets. First compare further training alone with a small
set of forecast-age, missingness, estimated wind uncertainty and climb-prediction features.
For the camera profile compare the frozen Predictive proposal with learned acceptance of
that proposal. Give both arms the same data quality mix and keep steering authority fixed.
A blank view must use the same cockpit pilot for that flight.

* If the new inputs help, mask each group at evaluation and retrain without the strongest
  group as a check. Keep only features whose benefit survives a matched comparison.
* If a cockpit skill and the uncertainty inputs each help on their own, fly the four
  combinations, including neither. A combined pilot must improve on the better single change.
* If neither helps, spend the next block on a different diagnosed failure or a sensor
  realism check. Avoid a broad sweep of reward weights, larger networks or new RL algorithms.
* If the simulator is the bottleneck, isolate the correction, test it and replay both
  incumbents. Stop promotion work if there is too little time to establish fair new controls.

### Day 4 · Decide what to keep

Deliver one scorecard per profile, paired changes by seed and weather, completion and
continuous reserve, common-finish speed and circling, field outcomes, and a list of
cases where the agent behaved unlike a pilot. Include synchronized flight and altitude
plots, a gain and a loss replay if available, and the exact case IDs. Report the cost
of the decision in latency and model size.

Each branch gets a decision to **recommend, retain for study, reject or mark incomplete**.
A winner must clear the [locked evidence rules](protocol.md#promotion). Leave the results
and recommended checkpoint locally for review. No automatic merge, push, deployment or
replacement of Core.

## Priorities

The default pilot gets first claim on compute. The optional camera is secondary.
Confirmation time takes precedence over another training run. If the evidence is weak,
we keep Core and Predictive. If the budget or deadline intervenes, the last verified
checkpoint, completed evidence and outstanding work remain available.

The schedule and experiment state are managed separately from this plan.
