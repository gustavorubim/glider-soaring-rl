# Counterfactual thermal decisions • evaluation protocol

Start at the packaged autonomous pilot. Keep its cockpit, actuator limits, physics,
training reward and deterministic deployment unchanged. No probe, planner, auxiliary
model or future state at deployment. All training methods are warm starts.

## Data and interventions

Use the balanced launch sampler in fork_flights.courses. Changing and shifted
panels have six families each. The second panel adds 1,000,000 to each base.

| Set | Base | Per family per panel | Use |
|---|---:|---:|---|
| Teaching | 161110000 | 12 | Up to four forks per launch, at least 600 s apart |
| Diagnostic | 163110000 | 4 | First eligible fork to task end, no training or selection |
| Validation | 166110000 | 3 | Nominate one method and lock representative seeds |
| Test | 168110000 | 10 | All methods, only the nominee qualifies |

Trigger on a recent turn of at least 270° in 30 s, current bank over 20°,
some gross climb above 0.35 m/s in those 30 s and a 12 s mean below 0.65 m/s.
Include low and high encounters. This is a proxy, not proof of a weakening thermal.
Require a started task, over 1.5 km to next target and over 480 s available.
Copy all state, including instrument history and random streams. Verify agreement
of the parent continuation step by step and of random streams and thermal
evolution at the common horizons. Same sky allows different local air along
different paths.

Compare normal continuation, departing now, turning for one or two more orbits
or seeking 80 m more height. Interventions hold a fixed bank command in the
existing direction (90 s cap), then steer toward the wind-corrected target for
40 s. The parent resumes control. These are imperfect alternatives. Measure at
120 and 480 seconds using progress in km plus 0.85 times the change in usable
energy credit (30 km per 1000 m above 300 m relative to 24 m/s, capped at
remaining distance). Charge 4 km for crossing below 300 m from above, reward
a finish with 30 km plus 25 m per unused second, charge 30 km for failure.
These are heuristic training values. Test scores use actual task outcomes.

## Training

Three seeds (165110000, 165120000, 165130000) per method. Each gets 196,608
additional PPO transitions on shifted currhard. Practice receives PPO alone.
Short and long first imitate preferred actions using the 120 s and 480 s scores
respectively. Value uses out-of-fold 480 s advantage predictions from the initial
cockpit history, keeping all forks of a flight together. Also fit on the full
teaching set for a separate diagnostic on held-out forks. A preference requires
over 0.4 km improvement over normal. Use every third second of the first 72 s
of the selected maneuver and regularize toward the original policy. Offline
demonstrations cost extra simulation and optimization beyond the PPO budget.

## Decision

Rank the three methods by mean validation cost, breaking ties by more reserve
finishes then method name. Cost is elapsed time divided by deadline for a finish,
one for any failure. For each method lock the middle validation seed by cost,
breaking ties by seed. Freeze model hashes before testing.

Apply the preceding study's 12 checks. Require lower pooled test cost than both
the baseline and practice. In **each** panel versus baseline require the lower
95% bootstrap limits for finish and reserve differences above −2 percentage
points, mean paired time ratio below one and less circling on shared finishes.
Require no overall finish or reserve count loss for the individual representative.
Reserve means a finish never below 300 m. Use 6,000 crossed bootstrap draws
(seed 156110000) resampling training seeds and paired courses within panel and
family. Three training seeds limit precision. Other comparisons, fork preferences,
weak-turn behavior and replays are descriptive. No post-test substitution.
