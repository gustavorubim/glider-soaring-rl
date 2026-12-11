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

| Run | Change | Finished | Crashed | Progress | Climb (m) | Circling climb (s) | Train steps | Train time |
|---|---|---|---|---|---|---|---|---|
| shipped 22M | original checkpoint from the repo | 0/10* | 10/10* | 0.47 | 29 | 13 | 22.4M | n/a |
| baseline | original settings (RecurrentPPO, BC init, legacy obs and reward, lr 3e-5, n_steps 8192) | 0/30 | 30/30 | 0.00 | 132 | 0 | 524k | 40 min |
| c1_energy | baseline + energy reward | 0/10** | 10/10** | -0.47 | 76 | 0 | 524k | 42 min |
| c2_energy_hp | c1 + lr 3e-4, n_steps 2048, clip 0.2, no dropout | 0/30 | 30/30 | 0.46 | 160 | 97 | 508k | 36 min |
| c3_mlp_ego | energy reward, egocentric obs, MLP PPO with 4-frame stack, no BC | 2/30 | 28/30 | 0.81 | 107 | 22 | 2.0M | 15 min |
| c4_mlp_ego_demo | c3 + warm start from scripted thermalling pilot | 21/30 | 9/30 | 0.92 | 589 | 496 | 2.0M | 15 min |
| scripted pilot | reference, hand-coded thermalling | 23/30 | | | 641 | 637 | | |

\* 10-episode eval, same seeds. \*\* final in-training eval (10 episodes).

## Notes per iteration

- **baseline.** Never finishes, never circles in lift. The BC-initialised policy starts by flying away from the
  course (progress about -0.5 at step 0) and PPO with lr 3e-5 barely moves it in 500k steps.
- **c1 energy reward only.** No gain inside 500k steps: the frozen-ish BC policy is still the limit. Kept the
  reward anyway because it is the one that ranks a finishing thermaller above a crashing glider.
- **c2 learning settings.** Progress 0.00 to 0.46, still no finishes, 10 percent faster per step.
- **c3 egocentric MLP.** 10x the throughput (2.3k steps/s). Learns to glide 80 percent of the course in the
  first 100k steps, then plateaus: it rarely discovers circling, so it lands out before the finish.
  (Three changes at once versus c2; they belong together because the BC weights only fit the old observation.)
- **c4 scripted-pilot warm start.** 200 demonstration flights on training seeds 0 to 199 (pilot finished
  140/200), actor fit by MSE and critic by discounted returns, then the same PPO as c3. Starts at 2/10 (the
  imitation is imperfect) and reaches 7 to 10 of 10 between 0.6M and 2M steps. Winner so far.
  The final checkpoint is noisy (10/10 at 1.3M, 7/10 at 2M), which motivates c5.
- **c5 (running).** c4 for 5M steps, checkpoint every 250k, pick the best on validation seeds 20000+.
