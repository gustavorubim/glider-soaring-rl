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

---

# Phase 2: larger tasks and a general agent (Dec 11)

Goal from Gustavo: a much larger triangle that needs many thermals, then a glider that can be sent on
any task and complete it. Same priority order: completion first, then thermal use.

## How many thermals the small-triangle champion uses

`experiments/thermal_use.py` counts a thermal as used when the glider circles in it (bank > 15°,
climb > 0.3 m/s, within 1.5 radii of its centre) for at least 30 s and gains at least 50 m there.
On the 3 × 15 km easy triangle the champion's finished flights use **2.0 thermals on average, and 10 of
27 finish on a single thermal**. From the 1000 m start the glider can glide about 28 km of the 45 km.

## Large triangle (level `xl`)

3 × 50 km legs (150 km), same thermals (0.5 per km²) and wind (0.5 m/s) as easy, time limit 6 h.
Levels `easy30` (3 × 30 km, 4 h) and `xxl` (3 × 80 km, 9 h) are also defined in `run.py`.
Test set: the same 30 env seeds 10000 to 10029, now on `xl`.

| Agent | Finished | Crashed | Progress | Climb (m) | Circling climb (s) | Time aloft (s) | Thermals per finished flight |
|---|---|---|---|---|---|---|---|
| Small-triangle champion (c5) | 0/30 | 30/30 | 0.00 | 139 | 170 | 1745 | |
| Scripted pilot | 2/30 | 28/30 | 0.43 | 917 | 941 | 4412 | 13.5 |
| Large-triangle agent (x1 @ 2.25M) | 14/30 | 16/30 | 0.74 | 2793 | 2840 | 6973 | 10.6 |
| **General agent (g4 @ 3.5M)** | **29/30** | **1/30** | **1.00** | **5231** | **5463** | **14347** | **15.4** |

The small-triangle champion fails from the start on `xl`: its distance features are far outside
what it saw on easy, and it glides straight down.

Iterations on `xl` (10 validation episodes, seeds 20000+, every 250k steps):

- **x1, champion fine-tuned on xl:** 7/10 at 500k and 9/10 at 2.25M, but it swings between 0 and 9.
  This is the same drift back to straight gliding seen in phase 1. Kept as the large-triangle agent.
- **x2, warm start from scripted-pilot demos on xl:** 0/10 throughout. Loss.
  The pilot was first tuned on validation seeds (ceiling 2400 m, lift threshold 1.0 m/s, max 1200 s per climb).
- **x3a, champion on easy30 as a curriculum step:** 9/10 on easy30 at 750k, then drifted. Not continued, because
  the general run below made it moot.
- **x4, x1 with 4× longer rollouts (n_steps 8192):** best 6/10. No better than x1.

## Random tasks and the held-out test suite

`soaring_rl/envs/task_generator.py` draws a new task on every reset (`SoaringEnv(task_sampler=...)`,
level `gen` in `run.py`):

- **Shape:** 1, 2 or 3 turnpoints, giving an out-and-return, a triangle or a quadrilateral. Turnpoints are placed at
  random angles and distances, with every leg at least 15% of the course.
- **Size:** 30 to 200 km.
- **Conditions:** thermal density 0.25 to 0.7 per km², mean wind 0 to 5 m/s.
- **Time limit:** distance at 25 km/h, clipped to 2 to 10 h.

The held-out suite (`TEST_BUCKETS`) is 9 groups of 20 tasks. Group k uses env seeds 30000 + 1000k + i,
which training (seeded from the PPO seed) and validation (20000+, 21000+) never use. Four groups go
outside the training range: 250 to 300 km, thermal density 0.15 to 0.2, wind 7 to 8 m/s, and 5 turnpoints.
`experiments/eval_suite.py` runs an agent on every group; `experiments/plot_suite.py` plots them.

### Training the general agent

Every run is MLP PPO, egocentric obs with a 4-frame stack and the champion's hyperparameters, initialised
from x1 @ 2.25M unless noted. The validation set is 20 `gen` tasks per point; candidates were then re-scored on 50
fresh `gen` tasks (seeds 21000 to 21049).

| Run | One change | Best on 20 val | 50 fresh val | Verdict |
|---|---|---|---|---|
| x1 @ 2.25M (no general training) | | 7/20 at step 0 | 7/50 | reference |
| g0 | init from the small-triangle champion instead | 2/20 | | loss, killed at 1.5M |
| g1 | fine-tune on `gen` | 7/20 at step 0, then 2 to 4 | | loss: drifts to gliding |
| **g2** | **height valued at L/D 34 in the potential (was 20)** | 9/20 | 17/50 | **win** |
| g3 | g1 with gamma 0.999 | 6/20 | | loss, killed at 2.25M |
| **g4** | **g2 plus wind in the observation** | 10/20 | **23/50 at 3.5M**, 22/50 at 5M | **win, the general agent** |
| g5 | g4 with target_kl 0.02 | 9/20 | | loss, killed at 3.25M |
| g6 | g4 @ 3.5M continued at lr 1e-4 | 11/20 | 23/50 at 500k, then drifted | no gain |
| g2, seed 1 | g2 with another seed | 8/20 | | weaker: seed sensitivity remains |

Two changes did the work:

1. **Value height at the glider's real glide ratio.** The energy potential converted height to range at L/D 20,
   but the ASK-21 model glides at 34. So plain gliding earned reward on every step, and the crash that ends a
   glide-only flight came thousands of seconds later, where gamma 0.995 discounts it to nothing. With L/D 34,
   gliding at best speed is reward-neutral. Only climbing and flying more efficiently than a straight glide pay,
   and the drift stopped. A longer horizon alone (g3, gamma 0.999) did not fix it.
2. **Let the agent see the wind.** `EgocentricObservationWrapper(wind=True)` adds the mean wind at the
   glider's height along and across its heading. Old models are widened with zero weights on the new inputs
   (`run.py: widen_obs`), so they start out flying exactly as before.

### Held-out suite results (20 unseen tasks per group)

| Test group | Scripted pilot | Small-triangle agent | Large-triangle agent | General agent |
|---|---|---|---|---|
| in_dist (training range) | 2/20 | 1/20 | 1/20 | 5/20 |
| short_30_60km | 12/20 | 7/20 | 8/20 | 14/20 |
| long_150_200km | 1/20 | 0/20 | 1/20 | 3/20 |
| weak_day_0.25_0.35 | 2/20 | 1/20 | 1/20 | 6/20 |
| windy_4_5 | 1/20 | 1/20 | 1/20 | 2/20 |
| stress_long_250_300km | 1/20 | 0/20 | 0/20 | 1/20 |
| stress_weak_0.15_0.2 | 1/20 | 0/20 | 1/20 | 3/20 |
| stress_wind_7_8 | 0/20 | 0/20 | 0/20 | 0/20 |
| stress_5_turnpoints | 4/20 | 3/20 | 6/20 | 13/20 |
| **total** | **24/180** | **13/180** | **19/180** | **47/180** |

The general agent's finished flights use 4 thermals on short tasks, 14 to 15 on long ones and up to 35 on
the 250 to 300 km group. On the easy triangle it finishes 23/30 (the small-triangle champion 27/30). It loiters
more there, with 3.5 thermals and 1499 s circling per finished flight, against 2.0 thermals and 602 s for the champion.

## What limits generality now

- **Wind.** In the simulator, thermals are fixed to the ground while the glider drifts with the wind. At 5 m/s a
  glider circling a 450 m thermal is blown out of it in about a minute and a half. Real thermals drift with the
  wind, so this makes windy days harder than they should be. Every agent fails at 7 to 8 m/s. Making thermals
  drift with the wind is the next physics fix.
- **The time limit.** The time limit is 25 km/h over the course. Many in-distribution failures are weak-day or
  long tasks that may not be possible at that speed even for a good pilot. No reference pilot sets a ceiling here.
- **Seed sensitivity** is still there: g2 with seed 1 was clearly weaker than with seed 0.
- **Small test groups.** 20 tasks per group gives wide intervals: 5/20 is 11% to 47%. The in-distribution group
  was re-run with 100 tasks (see below).

### In-distribution re-run on 100 tasks (seeds 30000 to 30099)

| Agent | Finished | Crashed | Progress | Climb (m) |
|---|---|---|---|---|
| Scripted pilot (tuned) | 18/100 | 82/100 | 0.53 | 834 |
| **General agent (g4 @ 3.5M)** | **55/100** | 43/100 | 0.72 | 2545 |

The first 20 of these seeds held 5 general-agent finishes, so the 5/20 in the table above was an unlucky draw.
The 55% here agrees with the 46% (23/50) on fresh validation.

GIFs: `docs/media/phase2/` has 3 large triangles (small-triangle agent vs general agent), a 197 km
5-turnpoint task the scripted pilot fails, and a 167 km out-and-return (both against the general agent).
Plots: `experiments/results/plots_gen/`. The general agent is `experiments/results/g4_ld34_wind/seed0/ckpt/model_3500000.zip`
(use `--ego-wind`; its config.json is beside the checkpoint folder).
