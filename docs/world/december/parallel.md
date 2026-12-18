# Parallel research and a separate progress thread

**Approved on December 18.** December 18 at 17:36 through
December 23 at 08:00 Eastern. The [research questions](README.md), [weather model](atmosphere.md)
and [evidence rules](protocol.md) define what the team may do.

## What runs at the same time

While the computer flies a frozen experiment, two developers can build the next two
comparisons and an independent reviewer can check the last completed result. This chat
coordinates the programme. A separate sidebar conversation, **Glider Research Updates**,
answers questions using a published snapshot.

```mermaid
flowchart LR
  A[Orchestrator] --> B[Atmosphere developer]
  A --> C[Flight policy developer]
  B --> D[Tests and frozen commits]
  C --> D
  D --> E[Local queue]
  E --> F[One GPU study at a time]
  F --> G[Verified flight files]
  G --> H[Independent reviewer]
  H --> A
  A --> I[Published status snapshot]
  I --> J[Glider Research Updates]
```

## People, agents and authority

| Role | Responsibility | Boundary |
|---|---|---|
| Orchestrator in this thread | Assign bounded tasks, authorize the next run, check allowance, decide whether to continue and publish status | Sole owner of the queue, branch integration and shortlist. Cannot waive a failed evidence rule. |
| Atmosphere developer | Build the point-in-time weather replay, local heat map, sensor faults and forecast tests | Own branch and synthetic fixtures. No access to sealed outcomes. No fitting on the Florida logs. |
| Flight policy developer | Build the detour controls, cockpit skill experiments and paired PPO continuations | Own branch and tests. Work ahead on interfaces and controls. Wait for evidence before choosing variants. |
| Independent reviewer | Recompute paired results from completed batches, check for hidden inputs and inconsistent controls, and write a recommendation | No edits to the candidate or queue. A different agent reviews code the reviewer helped author. |
| Local study runner | Run approved jobs, allocate resources, save checkpoints, record failures and recover interrupted work | Executes a fixed manifest. Cannot create experiments, change thresholds or promote a pilot. |
| Updates thread | Explain progress, link plots, answer follow-up questions and flag stale data | Read summaries only. No dispatch, file changes, steering or access to raw flight records. |

The coordinator and three specialist slots are the maximum concurrent research team.
Use short assignments and restore context from the ledger after a restart. Scheduling
is a local process, so it need not consume a model slot. For a promotion candidate,
use one freed developer slot for a second review by someone who did not author the
candidate. If that is impossible, mark the decision pending independent review.
The reporting thread receives scheduled updates and has no permanent worker.

## First handoffs

| Window | Atmosphere developer | Policy developer | Runner | Reviewer |
|---|---|---|---|---|
| Start | Check weather publication times and dropout behaviour | Prepare age threshold and matched random veto | Test stop and resume controls, then reproduce Core and Predictive | Verify the input boundary and control hashes |
| Dec 19 | Generate the first retrospective Florida heat map and compare visited climb and cruise locations | Prepare centring, departure and wind diagnostic interfaces | Run accepted instrument checks and detour controls | Audit timestamps, sample selection and the baseline reproduction |
| Dec 20 | Compare the existing 1 km map with advection and local instrument updates | Implement the two skills with the largest recoverable losses | Score one ready study while the next is being built | Check per-condition performance and whether predictions beat simple controls |
| Dec 21 | Prepare compact forecast inputs only if the prediction tests pass | Train matched PPO arms and prepare one justified combination | Prioritize full five-seed comparisons over extra variants | Reproduce finalists and close nominations by 08:00 on Dec 22 |
| Dec 22–23 | Document forecast limitations and prepare maps | Prepare plots and replays using demonstration starts | Score the frozen shortlist on unused dates | Verify the decision, adverse cases and replay receipts |

**Example.** While all five Core seeds fly, one developer can implement wind advection
and the other the detour controls. Once the weather comparison finishes, the reviewer
checks it against persistence, the current map and the displaced control. The runner
can already be evaluating a different approved skill. If the map shows no usable gain,
cancel the dependent PPO arm and spend that time on the next diagnosed failure.

## Prevent interference

* Use the prepared research checkout as the runner. At activation verify its clean
  state and bring the final reviewed planning documents into the study base before
  branching. The research code stays pinned to the approved parent. Add at most two
  temporary source checkouts, one per developer, under the ignored research directory.
  Each developer works on a separate `codex/dec23-*` branch. Share only immutable data.
  Keep compiled caches, tests, checkpoints and scores separate. Leave the user's checkout
  available. Never switch the runner's branch while a job is active.
* Freeze a shared observation schema and test fixtures first. While simulations run,
  developers work on experiment modules, adapters and tests. Changes to
  `soaring_rl/world/` wait for a drained queue, a fresh cache, new audits and rescored
  controls. If a dependency changes, mark downstream results stale.
* The coordinator records the hypothesis, parent commit, dependencies, cost cap, hashes,
  commands, seeds and expected outputs. A branch can be ready for review while its
  parent result is pending. No speculative result can enter the leaderboard.
* One GPU-heavy study at a time. Start with five scoring workers and three Numba threads
  each. Keep CPU capacity for implementation, replay and review. Reduce worker count if
  memory or wall time deteriorates. Preserve the 1,536-aircraft batch and five seeds.
* The runner writes complete batches atomically. The reviewer reads only finished
  files, checks that tasks and controls match, and records the reason to advance,
  revise, reject or quarantine. The coordinator chooses the next eligible study.
  Never advance on a partial mean. Seal confirmation until nomination closes.
* Before launch, dry-run duplicate dispatch, restart, checksum failure, stale leases,
  missing budget readings and the deadline. Verify the status thread can read a
  sample snapshot without writing to the ledger. A failed check blocks the affected
  function. Do not claim that unattended execution is active until verified.

## How you follow progress

**Glider Research Updates** is a separate conversation in this project. The local app
binds the timer to its creator, so a single 15-minute supervisor sends it a request to
report on the latest snapshot each hour from 07:00 through 22:00 Eastern. The reporter
has no schedule to maintain. The coordinator records the last delivered slot to avoid
duplicates. The first daytime bulletin is December 18 at 18:00. Include one daily review at
08:00 and the final report at the deadline. You can ask for a fresh summary in between.
Questions there stay there. Use **this thread** for a pause, a new direction or a change
to the budget. This separation is enforced by task instructions and by keeping the
reporter out of the queue. Both threads still share the same operating-system permissions.

The coordinator publishes an aggregate snapshot under
`experiments/results/dec23/status/latest.json` and a readable `latest.md` with a matching
revision and timestamp. Update by atomic replacement. Include the last verified result,
current jobs and progress, branches being built, awaiting reviews, next decision, issues,
budget reading and next check. Exclude raw telemetry, identifiers, private paths and
unopened confirmation scores. A result is provisional until its review has passed.

A typical update answers five questions.

1. What is flying now, and how many seed batches finished?
2. What is being built in parallel?
3. What changed since the last update, with which baseline and uncertainty?
4. What decision follows, and what is blocking it?
5. When was this checked, and how much time and weekly allowance remain?

If the snapshot is over an hour old, report the last verified time and label the state
unknown. The reporter cannot restart work. If a separate recurring thread cannot be
verified, leave the local status files available and report the limitation to the user.
Do not quietly route routine updates into the orchestration chat.

## Stopping together

All work shares one deadline, one budget and one list of eligible experiments. Maintain
the 16-variant ceiling. Stop dispatch at 55% weekly allowance remaining. At 50% or less,
or on an unavailable reading, suspend all automatic work, including periodic summaries.
Use time-limited worker leases and a local deadline independent of model availability.
Send an exceptional stop notice when possible. Never extend the window automatically.
After a normal finish, close the supervisor schedule and provide the branch list, results and
checkpoint recommendations locally. No push, merge into main or deployment.
