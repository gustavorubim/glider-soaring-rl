# Learning and acceptance experiments

## 1. Isolate the value of instruments

Keep two references. The packaged pilot with its existing assumptions measures
continuity. An equally trained model restricted to reproducible measurements is
the scientific control. For direct comparisons use the same streams, masks,
actions, aircraft, training starts and PPO budget. Do not compare a privileged
synthetic cloud grid against a camera-free agent as if only MC changed.

| Arm | Difference from measured control | Question |
|---|---|---|
| M0 | Neither MC nor an explicit speed target | Can raw instruments suffice? |
| M1 | Pilot-selected MC, validity, source and auto/manual mode | Is knowing the pilot's setting helpful? |
| M2 | M1 plus polar-derived speed, wind correction, next and final margins | Is calculating the implications helpful? |
| M3 | M2 plus independently estimated next climb distribution and uncertainty | Does learning the opportunity cost help? |
| T | Best validated instrument set plus lift trend, core drift and confidence | Do acquisition, centering and departure improve? |
| W | T plus as-issued forecast, then satellite, then timely peer reports separately | Which online sources add reliable value? |

MC is a setting in m/s. Keep it separate from a predicted climb distribution and
a speed-to-fly output in m/s. In simulation randomize plausible settings and
changes independently of hidden future lift, then model observed pilot changes
causally. Replay actual changes when available. Test stale, missing, zero,
overconfident and deliberately varied settings on matched flights. Compare a
conventional MC strategy offline as a separate reference. Never force the RL
pilot to obey it. Disable all external steering during autonomous qualification.

Suggested screening budget per arm is three matched seeds and 262,144 PPO steps
each from a common checkpoint with new input weights initially zero. Retain a
fixed input width across masks. Measure sample efficiency and action sensitivity.
If pretraining or recurrent architecture changes, rerun the matching controls.
Repeat promising recipes from scratch with at least five seeds and a budget
chosen before test. Reserve separate whole days, pilots, airframes and regions
for generalization. Use matched training budgets, including supervised examples,
and report extra data generation and compute.

## 2. Supervised fine-tuning (SFT) and autonomous RL

1. Pretrain a history encoder to predict distributions of future measured climb,
   energy change, next usable lift and task progress. Compare eight frames to a
   recurrent model with minutes of context. Fit scaling and priors only on the
   training partition. Split whole flights and co-flying days before windowing.
2. Supervise pilot intent where identifiable. Infer circling, departure windows,
   track changes, chosen corridors and persistence from logged tracks. Use
   confidence masks and time-based label windows. IGC ground speed is not an
   airspeed command. A change in altitude is not a pitch command. Use direct
   command labels only where measured, or from simulation. Include failed
   attempts, weak climbs and landouts. Do not label unvisited sky as sink.
3. Compare PPO alone, masked supervised initialization plus PPO, and the same
   initialization plus auxiliary outcome prediction. Keep replay-only future
   labels out of actor inputs. Train on partial observations with realistic
   missingness, instrument lag and forecast error. Allow the policy to generate
   its own off-demonstration trajectories. Use matched alternative futures in
   simulation to test leaving versus staying. Score through task end and retain
   uncertainty over plausible skies, especially below the usual reserve.
4. Test generalization to long gaps without lift, mixed weather, wind shear,
   clouds without useful lift, instrument drift, lost connectivity, novel
   aircraft and novel tasks. Start with Florida flatland. Require distinct
   terrain and airflow validation before mountain or wave experiments.

## 3. Does following the agent work?

A high score with a 1 Hz actuator does not establish that a pilot can reproduce
it. Keep the raw autonomous agent as an upper reference, then train a second
output for persistent intentions. Compare the following on identical weather.

- Autonomous direct control.
- A simulated follower tracking the plan with perfect response.
- A bounded follower with 2, 5 and 10 s reaction delays, control error,
  skipped cues, heading and speed rounding, turn-in lag and deviations.
- A follower using only conventional instrument cues, plus an unaided control.

Measure performance lost from plan compression separately from delay. Penalize
rapidly reversing advice during training. Log signal age, inference p50/p95/p99,
display age, cue changes per minute, ignored recommendations, abstention rate,
confidence calibration and loss of task performance relative to direct control.
Prototype one-second local inference and event-driven plan changes. Benchmark a
proposed 200 ms p95 software budget on target hardware. Test missed deadlines,
stale caches, reboot, network failure and unsupported inputs. Expire old cues.

Only after these pass, run randomized crossover trials in a simulator with the
same pilot flying matched weather with and without the research display. Balance
order, collect workload and disagreement reasons, and analyze at pilot/day level.
A useful agent must improve the follower's outcomes without increasing workload
or eroding reserves. Do not promise that mimicking the model reproduces its score.

## 4. Decisions to freeze before qualification

- Lock seeds, data rights, day splits, model and observation hashes, device
  profile, forecast cycles and all exclusions. Select by validation only.
- Report completion, reserve finishes, landouts, timeouts, minimum AGL,
  time low, matched XC speed, circling, weak-turn time, climb efficiency,
  smoothness and elapsed/deadline cost charging failures one. Separate single
  flight anecdotes from paired estimates. Track terrain, airspace and envelope
  violations individually. The legacy 300 m reserve is a simulator metric only.
- Proposed research gate against both controls: improve pooled cost, preserve
  completion and reserve in every panel (paired 95% lower bounds above −2 pp),
  improve shared-finish time, and show no worse combined low-altitude exposure
  or circling. Pre-size confirmation from pilot discordance and day clustering.
  Resample both training seeds and independent days. Inconclusive means retain
  the incumbent. Require independent replication on new weather.
- Apply a separate gate to the display. The delayed follower must beat the
  conventional follower under the same reserve tests, with useful calibration
  and no stale or invalid cues in fault tests. Repeat under realistic pilot
  response distributions. A pass advances only to simulator evaluation.
