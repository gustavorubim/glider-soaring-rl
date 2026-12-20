# Unattended research protocol

**Archived December 20, 2026.** Research ended before nomination and confirmation.
This document records the original study design. No execution is authorized.

[Four-day roadmap](README.md) · [Parent evidence](../trust/README.md) · [Aircraft and models](../../../models/world/README.md)

**Research protocol.** All times are Eastern, UTC−05:00 on these dates.
The [parallel execution plan](parallel.md) was approved on December 18.

## Maintaining a fair comparison

* Pin `7071c09` as the starting code. Record the five Core parents, finder, lift estimator,
  Predictive weights, simulator, data, toolchain and configuration hashes. Reproduce a
  published validation batch before starting a new comparison. Investigate any drift.
* The primary cockpit comparison is Core versus the cockpit candidate with **no optical
  input**. Use normal and 1.6× gusts, weighted equally. Both retain the same declared
  aircraft, task, onboard instruments and weather feeds. If a new input needs a new sensor
  model, give the same sensor stream to the controls. Under identical observations the
  existing policy may ignore additional fields.
* The optional camera comparison uses Core, Predictive and one camera challenger. Average
  standard and mixed views at normal and 1.6× gusts equally. Count Core's identical results
  once per gust level in the flight ledger. Require cold-start camera blackout to reproduce
  its paired cockpit parent. Test mid-flight loss from a common snapshot without assuming
  that two already divergent trajectories should coincide.
* The challenge panels are separate. Use a 15-minute weather-link outage beginning 10
  minutes after launch, a stale satellite report with the actual timestamp, instrument
  drift within the existing error model, and 2.5× stress. Add displaced cloud detections
  for camera pilots. Use the existing large-eddy validation skies as a transfer diagnostic.
  The outage schedule and stress levels are experimental probes, with no claim about their
  real prevalence. Record the last received forecast and satellite timestamps separately.
* Audit the observation builder **and** the path from observations to commands. Mask hidden
  state downstream of measurement, change future weather while holding issued data fixed,
  replay identical delivered records, and test flight resets and dropout recovery. A changed
  command on identical delivered history blocks that arm. A shared leak blocks the whole
  comparison until fixed. Keep the 10-second cadence, small networks and common field guard.
* For simulator work, start with the existing [audit](../audit.md) and [calibration](../calibration.md).
  Use rights-cleared data only. Split logs by date, region and pilot. Keep names and raw
  tracks out of Git. If evidence is missing, vary assumptions in sensitivity tests and
  leave the reference physics unchanged. Stop workers before simulator edits, isolate
  compiled caches by revision, then rebuild the affected baselines from scratch.

## Queue and branches

| Proposed branch suffix under `codex/dec23-` | Deliverable before advancing |
|---|---|
| `audit` | Reproducibility check, input audit, prospective calendar, task manifest, run ledger and tested stop controls |
| `atmosphere` | [Weather replay and local thermal prediction](atmosphere.md), then a policy comparison only after a forecast gain |
| `detours` | Confidence, age-only and random-veto controls with the same steering gain |
| `centre`, `departure`, `wind` | Separate cockpit experiments ordered by failure evidence |
| `ppo` | Equal-budget feature and masked continuations, with a separate camera comparison if justified |
| `combine` | At most one combination of two independently useful changes, with both single controls |
| `confirm` | Frozen nominees, control hashes, independent scorecards, replay receipts and recommendations |

Each branch starts from the same verified study base unless its manifest names an accepted
validation parent. Isolate runs in one dedicated research checkout, with up to two
temporary developer checkouts on activation. Retain the user's working directory.
No edits to a running revision. Serialize changes to the runner and use parallel
workers within one revision. Keep failed results and the reason for every fork. Never reset
other work, delete branches, push, or merge into main during this window.

For each experiment, write the hypothesis, parent, one change, controls, seed ranges, budget,
metrics and stop rule **before** the first scored flight. Commit the protocol and runnable
code locally. Run tests, train, score validation, inspect the dominant failures, log negative
results, and pick the next branch from the roadmap. Limit each question to one follow-up
that changes one factor. Do not cycle through minor hyperparameter changes.

At each 08:00 boundary, save a one-page local summary of completed runs, paired deltas,
failed checks, remaining time and the next hypothesis. If the planned runs finish early,
use spare time for sensitivity to task length and glider type, replaying borderline
decisions and reproducing the strongest result from a clean process. Keep that work on
validation. Do not expand the search after the shortlist is locked.

### Data and compute budget

* Use training weather from 2023–24. Use `split="val"` for selection only. Keep seeds for
  training, development, demonstration and confirmation disjoint. Give variants identical
  task and sensor random streams, independent of policy sampling. A smoke test can find a
  defect but cannot rank pilots.
* Use parent seeds 4, 1, 2, 3 and 5. Score 4,096 matched starts per seed and panel with
  1,536 concurrent aircraft. An initial PPO comparison uses 32 updates × 64 steps × 1,024
  gliders per seed, a final checkpoint and a same-budget control. Extend both to 64 updates
  only as the single follow-up if validation is promising. Freeze the finder except in
  the centring study. Specify the full [World reward](../trust/training.json) in each
  manifest. No reward retuning during these comparisons.
* Start at five workers with one torch thread and three Numba threads each. Measure throughput
  before adding jobs. The last study's 175 new batches took roughly two hours of simulation
  on this PC with five workers, excluding fitting, staging and review. This is a planning
  estimate. Cap the search at 16 new policy variants including controls and continuations.
  Reduce that cap if throughput drops. Preserve five seeds and the final test budget.
* Store raw scores, restart state, optimizer and RNG snapshots under ignored
  `experiments/results/world/dec23/<run-id>/`. Record the matching commit, commands, seeds,
  reward, hashes, elapsed time, errors and decision in the ledger and
  [experiment log](../../../experiments/EXPERIMENTS.md). Only skip complete, hash-matched
  batches. Re-run a damaged batch from its recorded seed.

### Selection and independent dates

Use validation to prioritize a gain of at least **0.5 points of completion** over the
relevant incumbent, with at least three positive seeds and no guardrail failures. These
are proposed screening thresholds. Compare any combined pilot with its best component
too. Break ties by continuous reserve, then common-finish speed, then model size.
If no pilot qualifies, keep the new dates sealed and spend the last day on validation
diagnostics, reproducibility and reporting.

A candidate pool of 96 calendar dates from April 2 to October 9, 2020, every other day,
had zero overlap with the local archives and recorded missing dates on December 18.
Rotate the six sites three positions from the previous 2020 schedule to separate
same-site days. Verify public archive coverage and recheck exclusions before use. Require
at least 12 complete dates per region. Keep the proposed list, any missing dates and
the final list in the manifest. These are fresh dates within familiar regions and a
previously seen year. Adjacent weather systems may be correlated.

Do not fly a candidate on these dates until both nominations are closed and code, data,
weights, seed sets, metrics and validation results are locked. Score the frozen set once.
Reserve any opened dates permanently, even after an interrupted test. Resume only the same
locked test. If the evidence cannot be completed as specified, mark it incomplete.

## Promotion

Recommend at most one pilot per profile. Apply these rules before inspecting independent
flights. A recommendation is a local research result. It does not change the default.

1. Beat the profile incumbent on primary physical completion with at least four positive
   seed differences out of five and a positive lower paired confidence bound. A camera
   challenger must also beat Core. Resample whole region-days and training seeds together
   for 4,000 draws after averaging repeated panels per task. Report 95% intervals for
   interpretation. For two possible nominations use 97.5% two-sided intervals for
   decisions, even if only one is evaluated. Report a multi-day block sensitivity check.
2. Against each required reference on validation and confirmation, allow at most 0.5 points
   lost in normal completion or continuous 300 m reserve, 0.5 km/h lost on shared normal
   finishes, and 0.25 points of extra no-field outcomes on any primary panel. Allow at
   most one point of lost completion in each locked challenge panel. Report all failures.
3. Report all starts and the forecast-only preflight subset, plus blue, cumulus, fading,
   high cloud, streets, weak and windy conditions. Separate timeouts, field cutoffs,
   no-field outcomes, guard interventions and reserve finishes. Compare paired speed,
   circling minutes, heading reversals, weak-lift dwell and bank changes. Flag large
   behavioural regressions for review. Do not substitute a different pilot after scoring.

## Unattended operation and stop conditions

The local queue runs the simulations. A periodic Codex check in the coordinating
thread inspects the ledger, evaluates evidence and chooses the next permitted branch.
Use one owner and a lock against duplicate jobs. Before leaving it alone, test an interrupted
batch, a stale worker, an unavailable budget reading and the deadline with a short dry run.
The PC must stay powered and awake, with Codex available for supervision. Do not change
power settings or install a persistent service.

* Check weekly Codex allowance before launching work and at each supervisor check,
  every 15 minutes. Honour the user's 50% remaining floor. Stop dispatch at 55% as a buffer.
  At or below 50%, or if usage cannot be verified, pause the queue and end automated
  research. Use expiring work leases so a missed check cannot leave it launching new jobs.
  Shared usage can change between readings. A precise account-wide cutoff cannot be guaranteed.
* Checkpoint at update and batch boundaries. Pause if free disk falls below 30 GB.
  Retry a transient failure once with the same seed. On GPU memory pressure lower worker
  count, keeping evaluation batch shape fixed. Quarantine repeat failures. Stop affected
  comparisons on a hash mismatch, nonfinite values, missing provenance or a failed input test.
* Freeze the shortlist by **Dec 22 at 08:00**. Stop starting flight batches by **Dec 23 at
  04:00**. Enforce a local hard deadline of **Dec 23 at 08:00**, save partial results,
  stop owned jobs and disable the recurring check. A late approval shortens the search.
  No automatic extension. Summarize stopped and unfinished work alongside completed results.
