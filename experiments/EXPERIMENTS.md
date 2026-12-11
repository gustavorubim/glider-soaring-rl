# Experiment log

Goal (from Gustavo): complete the circuit; within that, use thermals (loitering) as much as helps.

## Protocol

- Level: easy (3 legs of 15 km, 0.5 thermals per km2, 0.5 m/s wind, 7200 s limit, crash below 150 m).
- One training run per agent (training seed 0). Gustavo asked for one baseline and single challengers.
- Test set: 30 fixed episodes, env seeds 10000 to 10029, deterministic policy
  (`experiments/eval_model.py --eval-episodes 30`). Every agent sees the same tasks, thermals and start.
- In-training evaluation: 10 episodes on the same seeds (runs before c5), or 20 validation episodes on
  seeds 20000+ (c5 onward, used for checkpoint selection so the test seeds stay unseen).
- Metrics, in priority order:
  1. completion rate: finished the circuit inside 7200 s without crashing
  2. loiter use: circling climb seconds (bank over 15 deg while climbing over 0.3 m/s) and total metres climbed
  3. course progress (1 minus distance to go over task distance) and time aloft
- A challenger wins if its completion rate is higher, or equal with more circling climb.
- Compute: 4 CPUs, no GPU. Wall-clock is training time only (evaluation excluded), with up to four jobs sharing the CPUs.

## Results on the 30-episode test set

| Agent | Change | Finished | Crashed | Progress | Climb (m) | Circling climb (s) | Train steps | Train time |
|---|---|---|---|---|---|---|---|---|
| shipped 22M | original checkpoint from the repo | 0/10* | 10/10* | 0.47 | 29 | 13 | 22.4M | n/a |
| baseline | original settings (RecurrentPPO, BC init, legacy obs and reward, lr 3e-5, n_steps 8192) | 0/30 | 30/30 | 0.00 | 132 | 0 | 524k | 40 min |
| c1_energy | baseline + energy reward | 0/10** | 10/10** | -0.47 | 76 | 0 | 524k | 42 min |
| c2_energy_hp | c1 + lr 3e-4, n_steps 2048, clip 0.2, no dropout | 0/30 | 30/30 | 0.46 | 160 | 97 | 508k | 36 min |
| c3_mlp_ego | energy reward, egocentric obs, MLP PPO with 4-frame stack, no BC | 2/30 | 28/30 | 0.81 | 107 | 22 | 2.0M | 15 min |
| c4_mlp_ego_demo | c3 + warm start from scripted thermalling pilot | 21/30 | 9/30 | 0.92 | 589 | 496 | 2.0M | 15 min |
| **champion: c5 @ 1.5M** | c4 trained to 5M, checkpoint picked on 50 validation tasks | **27/30** | **3/30** | **0.97** | **701** | **565** | 1.5M | 11 min*** |
| scripted pilot | reference, hand-coded thermalling | 23/30 | 7/30 | 0.97 | 641 | 637 | | |

\* 10-episode eval, same seeds. \*\* final in-training eval (10 episodes).
\*\*\* time to reach the 1.5M checkpoint; the whole 5M run took 36 min.
Circling climb counted over finished flights only: c4 612 s, champion 602 s, pilot 801 s.
The baseline, scored under the energy reward instead of its own, flies identically (checked episode by episode).

Losses (validation, 20 episodes on seeds 20000+, best point during training):

| Run | Change vs c4/c5 recipe | Best validation finishes |
|---|---|---|
| c6_demo_fs8 | 8-frame stack (new warm start) | 2/20 |
| c7_demo_lr1e4 | lr 1e-4 | 5/20 |
| c8_demo_bcreg | auxiliary loss toward pilot actions (weight 0.5) | 5/20 at start, then 0/20 (stopped at 1.25M) |
| c9_demo_ent0 | no entropy bonus | 5/20 (stopped at 1.25M) |
| c10_demo_lrlinear | linear learning-rate decay | 5/20 (stopped at 1.25M) |
| c5_recipe_seeds | same recipe, training seeds 1, 2, 3 | 14/20, 5/20, 5/20 |
| c12_critic_warmup | 10 critic-only rollouts first, seeds 0, 2, 3 | 7/20 at best, no seed held |

Champion checkpoint selection (50 validation tasks, seeds 20000 to 20049): 1.5M 42/50, 3.75M 36/50,
4.0M 37/50, 4.5M 36/50, 5.0M 34/50.

## Notes per iteration

- **baseline.** Never finishes, never circles in lift. The BC-initialised policy starts by flying away from the
  course (progress about -0.5 at step 0) and PPO with lr 3e-5 barely moves it in 500k steps.
- **c1 energy reward only.** No gain inside 500k steps: the BC policy is still the limit. Kept the reward
  because it is the one that ranks a finishing thermaller above a crashing glider (see the review).
- **c2 learning settings.** Progress 0.00 to 0.46, still no finishes.
- **c3 egocentric MLP.** 10x the throughput (2.3k steps/s vs 220). Learns to glide 80 percent of the course
  in 100k steps, then plateaus: it rarely discovers circling, so it lands out before the finish.
  (Three changes at once versus c2; they belong together because the BC weights only fit the old observation.)
- **c4 scripted-pilot warm start.** 200 demonstration flights on training seeds 0 to 199 (pilot finished
  140/200), actor fit by MSE, critic by discounted returns, then the same PPO as c3. This is the change that
  made the agent thermal.
- **c5 longer training plus checkpoint selection.** Same run as c4 extended to 5M steps (identical first 2M
  steps, runs are deterministic). Training longer did not help; picking the best checkpoint on validation
  tasks did. The champion beats the scripted pilot that taught it on completion (27 vs 23 of 30), with fewer
  crashes, about the same climb and 900 s less time aloft per flight.
- **Robustness (main open problem).** The recipe works for 2 of 4 training seeds (0 and 1). In the others,
  PPO drifts from the warm-started thermalling policy into the "glide straight" local optimum within 250k
  steps, and none of lr 1e-4, entropy 0, lr decay, a behaviour-cloning auxiliary loss or a critic warm-up
  prevented it. A critic pretrained with the PPO discount (0.995) did not fit at all, so that fix is untested.
- **Engineering findings.** Evaluations ran 10x slower when several processes each used 4 torch threads
  (fixed: one thread per process). Trajectory files stored the next episode's task layout because the
  vectorised env auto-resets (fixed).

## What I would try next

1. A trust-region or KL constraint to the warm-start policy that decays slowly (for example AWAC or PPO with a
   KL penalty to the demo policy), or an off-policy learner (SAC) seeded with the demonstrations.
2. A discrete "circle left / circle right / cruise" option layer on top of continuous control, so thermalling
   is one decision instead of a held bank angle.
3. Harder levels (medium onward), sink between thermals and thermal drift with the wind, so the easy level
   stops being nearly glide-completable.
