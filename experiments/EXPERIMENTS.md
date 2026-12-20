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

GIFs of the baseline and the champion on the same tasks: `docs/media/phase1/`.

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

# Phase 3: realistic sky and partial observability

Gustavo's questions: is the number of thermals realistic, does the agent know where every thermal is,
and can it survive a sparse sky if, like a pilot, it only has a rough idea from the clouds? The final
test ("boss") should use a realistic density and partial observability, with density allowed in the
curriculum.

## What changed in the simulator

- **Realistic thermals.** The Allen (2006) model (NASA TM-2006-214382) gives an updraft diameter of
  D = 0.204 (z/zi)^(1/3) (1 - 0.25 z/zi) zi, about 0.13 to 0.15 zi mid-layer, and N = 1.2 / (zi D)
  updrafts per unit area. For a deep (2 to 2.5 km) boundary layer that is a radius of about 150 m and
  1.4 to 2.4 updrafts per km². (Corrected after phase 3: an earlier version of this note said 0.2 to 0.4 zi
  and a 1 to 1.5 km layer, which gives the wrong sizes; see `docs/thermal_realism.md`.) The phase 2 sky had about the right
  count per km of flight but thermals about three times too wide. `ThermalField(radius_mean=...)` now sets
  the width; the strength range is unchanged.
- **Partial observability.** Before phase 3 every agent read the exact lift at its own position and the
  exact mean wind; none saw thermal positions. Now:
  - `lift_sensor='vario'`: lift lagged 2 s (first order) plus 0.15 m/s white noise.
  - `wind_sensor='estimate'`: mean wind plus an AR(1) error, 1 m/s per axis, time constant 300 s.
  - Cloud cues (`soaring_rl/envs/clouds.py`): 70% of thermals get a cloud, placed with 400 m error per
    axis, strength guessed within a factor of about 1.6 (lognormal sigma 0.5), plus 30% extra clouds with
    no thermal. The agent sees a 7 x 7 map of 1.5 km cells in its heading frame (cell centres from 1.5 km
    behind to 7.5 km ahead, up to 4.5 km either side). Each cell is tanh(max over cues of s G(d, 600 m) / 2); max-pooling
    because a sum saturated in dense skies. Cues and sensor noise come from their own RNG stream, so the
    task, thermals and wind are the same with and without them.
- **Thermals drift with the wind.** The field is offset by the integral of the mean wind at the glider's
  height, and wraps round its bounds. Without drift a glider circling in 5 m/s of wind is blown out of a
  150 m thermal in under a minute. A first version moved the field with the 1000 m wind; gliders at other
  heights then drifted relative to their thermal (log profile), so it was replaced by the glider's own height.
- **Buckets** (`task_generator.py`): `BOSS` = 50 to 150 km, radius 150 m, 1.5 to 2.5 per km², wind 0 to
  3 m/s at 10 m (about double at 1000 m), vario, wind estimate, drift. `DENSITY_SWEEP` and
  `CONDITION_SWEEP` change one thing at a time. `CURRICULUM` (level `curr`) = 30 to 150 km, radius 150 to
  450 m, 0.1 to 0.7 thermal encounters per km (density = rate / 2r), wind 0 to 4, all sensors realistic.
  Older buckets draw exactly the same tasks as before.

## Training runs

All MLP PPO with egocentric 4-frame observations, wind inputs and the energy reward at L/D 34. The cloud
map adds 49 inputs per frame; `widen_obs` gives them zero weights so a widened model starts out flying
exactly like its parent. Validation: 20 boss tasks (seeds 25000+) every 250k steps, then 50 boss tasks
(seeds 25000 to 25049) for the final pick.

| Run | Change | Validation | Verdict |
|---|---|---|---|
| p1 to p3 | from g4, before drift existed | | superseded by drift, killed |
| r1 | from g4, curriculum, map, lr 3e-4 | 2/20 at 1.25M | loss, killed |
| r2 | from g4, boss sky directly, map, lr 3e-4 | 0 to 3/20, loiters near the start | loss: the curriculum matters |
| **r3** | **from g4, curriculum, map, lr 1e-4** | 8/20 at 1M; 17/50 | **win, base for the fine-tunes** |
| r3 seeds 1, 2 | same | 2/20, 6/20 | weaker: seed sensitivity again |
| r4 | r3 without the map | 0 to 3/20 up to 2M | loss: the map helps |
| f1 seed 0 | r3 @ 1M continued, lr 1e-4 | 8/20 at 500k, then 1/20 at 1M; 50 tasks: 18 at 250k, 21 at 500k | peaks early |
| **f1 seed 1** | **same, seed 1** | 9/20 at 250k, 2/20 at 750k; **26/50 at 250k**, 16/50 at 500k | **final agent** |
| f2 | f1 s1 @ 250k, lr 3e-5 | 10/20 at 250k, 5/20 at 1M | no gain, killed |
| f3 | f1 s1 @ 250k, lr 3e-5, wind 1 to 4 m/s | 10/20 at 250k and 1M; 50 tasks: 23 at 250k, 21 at 1M | no gain in wind |

Every fine-tune peaked within 250k to 500k steps and then declined, at both learning rates. The final
pick is the best of several 50-task scores, so 26/50 is optimistic; the held-out boss test below (11/30)
is the honest number.

## Held-out condition sweep (30 tasks per row, seeds 39000+)

| Bucket | Final agent | Scripted pilot | General agent g4 (exact sensors, no map) |
|---|---|---|---|
| boss | **11** | 4 | 2 |
| dens_2 | **10** | 4 | 2 |
| dens_1 | **3** | 2 | 0 |
| dens_0.5 | 0 | 0 | 0 |
| dens_0.25 | 0 | 0 | 0 |
| dens_0.12 | 0 | 0 | 0 |
| width_100m | 0 | | |
| width_250m | 23 | | |
| width_450m | 21 | | |
| wind_0 | 19 | | |
| wind_2 | 6 | | |
| wind_4 | 0 | | |
| wind_6 | 0 | | |
| km_50 | 14 | | |
| km_100 | 10 | | |
| km_200 | 7 | | |
| km_300 | 6 | | |

g4 here runs in the realistic sky with the vario and wind estimate it was not trained for (it reads them
in place of exact values); the pilot uses the vario.

## Findings

- **Density.** Below 1 thermal per km² nothing finishes, the scripted pilot included. The agent glides
  along the course line and does not search; its median 0.5 per km² flight uses no thermal. A pilot would
  deviate towards clouds there. The map helps on average (r4) but the agent does not yet use it to search.
- **Width.** 100 m thermals are almost never climbed; 150 m (realistic) is near the edge; 250 m or wider
  makes the agent reliable (23 of 30).
- **Wind.** The main weakness. On 16 boss tasks at 2.5 m/s (seeds 26000) the parent model r3 @ 1M finished 1; with the
  exact wind 1, without drift 1, without turbulence 2, and with the wind dropped to 0.5 m/s 8. So it is the
  wind itself, not the estimate, the drift or the gusts. In wind the agent climbs less (about 1500 m per
  flight against 2240 m calm) and circling carries it downwind off the course. Training with more wind (f3)
  did not help. Next ideas: speed-to-fly against the headwind component, and a reward or map that
  accounts for drift while climbing.
- **Length.** Finishes fall with distance (14, 10, 7 and 6 of 30 at 50, 100, 200 and 300 km): every extra leg is another
  chance to land out.

GIFs: `docs/media/phase3/` (made by `experiments/sweep_gifs.py`). Model: `models/cloud_map_agent/`.
Raw results: `experiments/results/suite_real/` (git-ignored); the final agent's table is also in
`models/cloud_map_agent/sweep.csv`.

# Phase 4: wind inputs in the course frame (December 2026)

## Diagnosis

On the held-out sweep the final agent climbs well in calm air and badly in wind: mean climb rate
while circling +0.22 m/s at wind_0, +0.11 at wind_2 and -0.20 at wind_4, with 577, 454 and 124 s
spent in lift over 1 m/s while not circling. Its two wind inputs are the wind along and across the
**heading**. While circling they swing by twice the wind speed every turn (about -0.7 to +0.7 at
wind_4), mostly outside what the policy saw in training, and the policy reacts to them.

Diagnostic on 20 validation tasks per bucket (seeds 100000 + 1000 k, matched), wind inputs zeroed:

| Bucket | Finished (wind in / zeroed) | Climb per flight | Progress |
|---|---|---|---|
| boss | 8 / 6 | 2458 / 2504 m | |
| wind_2 | 6 / 3 | 2716 / 3714 m | 0.72 / 0.52 |
| wind_4 | 0 / 0 | 649 / 3514 m | 0.33 / -0.11 |

Without wind inputs it climbs five times more at wind_4, but drifts downwind with its thermals and
makes no headway. So the wind information is needed for navigation and harmful for centring.

## Fix: wind in the course frame

`EgocentricObservationWrapper(wind_frame='course')` (`--wind-frame course`) gives the wind along and
across the line to the next turnpoint (positive along = tailwind). It is steady while circling (0.45
to 0.55 at wind_4) and, in straight flight towards the turnpoint, equal to the heading-frame value, so
the trained policy reads it without retraining. `models/cloud_map_agent_course/` is the final agent's
weights with this setting.

## Held-out sweep (30 tasks per bucket, seeds 30000 + 1000 k, both on the same machine)

The simulator is not bit-identical across machines (the final agent finishes 13 of 30 boss tasks on
the i7-13700F workstation, 11 where it was trained), so both columns were run on the workstation.

| Bucket | Final agent | Course-frame wind | Only final / only course |
|---|---|---|---|
| boss | 13 | 12 | 6 / 5 |
| dens_2 | 12 | **15** | 5 / 8 |
| dens_1 | 3 | 2 | 2 / 1 |
| dens_0.5, 0.25, 0.12 | 0, 0, 0 | 0, 0, 0 | |
| width_100m | 1 | **2** | 1 / 2 |
| width_250m | 23 | **29** | 1 / 7 |
| width_450m | 24 | **27** | 1 / 4 |
| wind_0 | 17 | 13 | 9 / 5 |
| wind_2 | 7 | **13** | 3 / 9 |
| wind_4 | 1 | **3** | 1 / 3 |
| wind_6 | 0 | 0 | |
| km_50 | 15 | **18** | 3 / 6 |
| km_100 | 9 | **15** | 4 / 10 |
| km_200 | 8 | **11** | 2 / 5 |
| km_300 | 7 | **11** | 2 / 6 |
| **total (510)** | **140** | **171** | **40 / 71** |

On the same tasks the course-frame agent finishes 71 that the final agent does not, and the final agent
40 that it does not (two-sided sign test p = 0.004). The calm-air bucket is the one clear loss (17 to 13);
with no wind the two frames differ only by the wind estimate's error (about 1 m/s), so this is most likely
the chaotic sensitivity of a deterministic policy to small input changes rather than a systematic effect.
Speed and climb per km on finished flights are unchanged (`docs/media/wind_course/quality.png`).

## Fine-tuning in the course frame (`models/cloud_map_agent_ft/`)

The course frame removes the swinging wind inputs, so the policy can now be trained on wind without
learning to react to them while circling. Fine-tunes start from `cloud_map_agent` with every weight
kept, including the wind input weights (zeroing them, `--reset-wind-weights`, lost: 3 to 13 of 120 on
validation).

**Selection protocol.** No checkpoint was ever picked on a held-out bucket. Every checkpoint (each 250k
steps) of every run was scored on 120 validation tasks: 20 each from boss, wind_2, wind_4, dens_1,
dens_0.5 and width_100m, seeds 100000 + 1000 k + i, where k is the bucket's index in the test list.
The few best were re-scored on a second validation set (seeds 200000 + 1000 k + i) to check for a
winner's curse. Only the selected checkpoint was then run on the held-out sweep.

**Recipe** (run o22, seed 0, 500k steps):

```bash
uv run python experiments/run.py --name o22_ent0 --seed 0 --level currhard --lr 1e-5 --n-epochs 10 \
    --ent-coef 0 --timesteps 3000000 --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map \
    --energy-ld 34 --eval-level test:boss --n-steps 2048 --clip-range 0.2 --eval-every 250000 \
    --eval-episodes 4 --eval-seed-base 25000 --save-evals --out experiments/results/overnight \
    --init-model models/cloud_map_agent/model.zip --wind-frame course --energy-wind
# the agent is ckpt/model_500000.zip; validate every checkpoint with experiments/val_queue.py
```

- `--level currhard`: a new curriculum with wind 0 to 6 m/s, thermal radius 100 to 450 m, and 0.05 to
  0.7 thermals met per km, so training sees the conditions that the condition sweep found hardest.
- `--energy-wind`: the potential counts the distance to go in still-air metres. Each remaining leg is
  scaled by best-glide airspeed / ground speed in the mean wind, so an upwind leg needs more height
  than a downwind one.
- lr 1e-5 and no entropy bonus: the policy is already good, and larger steps (lr 3e-5, o16) peaked
  lower and fell sooner.

**Validation, finished of 120:**

| Checkpoint | Validation | Second validation |
|---|---|---|
| main (`cloud_map_agent`) | 18 | 19 |
| course frame, zero-shot (`cloud_map_agent_course`) | 20 | 24 |
| o14 (currhard, energy-wind) seed 1, 500k | 34 | 30 |
| o15 (curr, plain potential) seed 1, 500k | 35 | 33 |
| **o22 (currhard, energy-wind, ent 0) seed 0, 500k** | **37** | **36** |

Across 12 seeds and variants, course-frame fine-tunes reach 21 to 37 at 250k to 500k steps.
Every one beats both baselines (`docs/media/course_finetune/val_curves.png`). They then decline. o14
seed 1 goes from 34 finished and 11 timeouts at 500k, to 19 and 40 at 1M, to 8 and 63 at 2M. The
cause is the shaping: the per-step reward 10 (Phi' - Phi) contains a standing term 10 (1 - gamma) Phi'
that pays for being high, and long fine-tunes learn to loiter high near the goal instead of finishing.
`--phi-cap` (no value for height beyond final glide) is being tested as a fix.

**Held-out sweep** (30 tasks per bucket, seeds 30000 + 1000 k, all on the same machine):

| Bucket | Final agent | Course frame | Fine-tuned | Only final / only fine-tuned |
|---|---|---|---|---|
| boss | 13 | 12 | **20** | 3 / 10 |
| dens_2 | 12 | 15 | **18** | 3 / 9 |
| dens_1 | 3 | 2 | **6** | 1 / 4 |
| dens_0.5 | 0 | 0 | **3** | 0 / 3 |
| dens_0.25, 0.12 | 0, 0 | 0, 0 | 0, 0 | |
| width_100m | 1 | 2 | **4** | 0 / 3 |
| width_250m | 23 | **29** | 18 | 8 / 3 |
| width_450m | 24 | **27** | 17 | 8 / 1 |
| wind_0 | 17 | 13 | **25** | 3 / 11 |
| wind_2 | 7 | 13 | **16** | 2 / 11 |
| wind_4 | 1 | **3** | **3** | 0 / 2 |
| wind_6 | 0 | 0 | 0 | |
| km_50 | 15 | 18 | **19** | 3 / 7 |
| km_100 | 9 | 15 | **22** | 3 / 16 |
| km_200 | 8 | 11 | **18** | 0 / 10 |
| km_300 | 7 | 11 | **15** | 2 / 10 |
| **total (510)** | **140** | **171** | **204** | **36 / 100** |

Paired on the same tasks, the fine-tuned agent finishes 100 that the final agent does not and loses 36
(two-sided sign test p = 4e-8). Against the course frame alone it is 86 against 53 (p = 0.006). Crashes
fall in every bucket (boss 14 to 6, km_100 21 to 7, wind_0 11 to 2).

**Regression: wide thermals.** On width_250m and width_450m it finishes 18 and 17, against 23 and 24 for
the final agent and 29 and 27 for the course frame. None of those failures crash. Every one times
out with 80 to 98 % of the course flown and 3300 to 7100 m climbed: in easy skies it flies too
cautiously and runs out of time (`docs/media/course_finetune/gif_width_450m_loss.gif`). This is
the same loitering drift seen in the longer fine-tunes, already present at 500k.

**Speed and energy** on finished flights (`docs/media/course_finetune/quality.png`): speed is similar to
slightly lower (boss 34 to 31 km/h, km_50 38 to 34), and climb per km flown is similar to slightly higher
(boss 36 to 39 m/km). It buys more completions with more height, not with faster flying.

## Capped potential (`models/cloud_map_agent_cap/`)

The course-frame fine-tune above gains in hard skies but times out in easy wide-thermal ones, and longer
fine-tunes lose more. Two changes fix that.

**1. Cap the potential at final-glide height** (`--phi-cap 0`). The per-step shaping 10 (Phi' - Phi) contains a
standing term 10 (1 - gamma) Phi', which pays for every second spent with a glide surplus. Capping Phi at 0 km makes
height beyond what is needed to glide home worth nothing, so that term can no longer pay for loitering high.
Without the cap, validation falls from 34 to 8 of 120 between 500k and 2M steps (o14 seed 1). With it, the
same recipe holds 43 at 2M (o25 seed 1).

**2. Select on easy skies too.** The six validation buckets (boss, wind_2, wind_4, dens_1, dens_0.5, width_100m) are
all hard. On them, caution looks like progress: an agent that stays up and times out scores the same as one that
crashes. Two easy buckets were added to validation, width_450m and km_200 (20 tasks each, validation seeds 100000 +
1000 k), and checkpoints are now picked on all eight (160 tasks, `val_queue.py --buckets ... width_450m km_200`):

| Checkpoint | Hard 6 (of 120) | width_450m (timeouts) | km_200 (timeouts) | All 8 (of 160) |
|---|---|---|---|---|
| main (`cloud_map_agent`) | 18 | 16 (4) | 5 (2) | 39 |
| o22 at 500k (`cloud_map_agent_ft`) | 37 | 9 (11) | 16 (0) | 62 |
| **o25 seed 1 at 750k (`cloud_map_agent_cap`)** | **46** | **19 (1)** | 11 (0) | **76** |
| o25 seed 1 at 2M | 43 | 10 (10) | 13 (3) | 66 |
| o36 seed 1 at 2M (timeout penalty 100) | 39 | 0 (20) | 13 (1) | 52 |

Longer training makes the agent more cautious even with the cap (750k against 2M). Making the time limit a terminal
state with a penalty (`timeout_penalty`, runs o35 to o37) made it much worse in wide thermals, so it is not used.

**Recipe** (run o25, seed 1, checkpoint at 750k): the o22 command above with `--phi-cap 0 --seed 1`.

**Held-out sweep** (30 tasks per bucket, seeds 30000 + 1000 k, all agents on the same machine):

| Bucket | main | course frame | fine-tune (o22) | **capped (o25)** |
|---|---|---|---|---|
| boss | 13 | 12 | 20 | **23** |
| dens_2 | 12 | 15 | 18 | **20** |
| dens_1 | 3 | 2 | 6 | **7** |
| dens_0.5 | 0 | 0 | **3** | 1 |
| dens_0.25, 0.12 | 0, 0 | 0, 0 | 0, 0 | 1, 0 |
| width_100m | 1 | 2 | **4** | **4** |
| width_250m | 23 | 29 | 18 | 28 |
| width_450m | 24 | 27 | 17 | **28** |
| wind_0 | 17 | 13 | 25 | **27** |
| wind_2 | 7 | 13 | 16 | **19** |
| wind_4 | 1 | **3** | **3** | 1 |
| wind_6 | 0 | 0 | 0 | 1 |
| km_50 | 15 | 18 | 19 | **22** |
| km_100 | 9 | 15 | **22** | **22** |
| km_200 | 8 | 11 | **18** | 13 |
| km_300 | 7 | 11 | **15** | 10 |
| **total (510)** | **140** | **171** | **204** | **227** |

Paired on the same tasks (only the baseline finished / only the capped agent finished): against main 27 / 114
(two-sided sign test p = 6e-14), against the course frame 44 / 100 (p = 4e-6), against the fine-tune 58 / 81
(p = 0.06). Timeouts: main 31, fine-tune 47, capped 19. Crashes: main 339, fine-tune 259, capped 264. On finished
flights it is as fast as main or faster (boss 34 to 35 km/h, wind_2 28 to 33) and climbs no more per km.

What it does not fix: long tasks (km_200 and km_300 lose 5 each against the fine-tune), strong wind (wind_4 1 of 30,
wind_6 1) and sparse skies (dens_0.5 and below, 2 of 90). One seed: o25 seed 0 peaks at 58 of 160, and seed 2 at 33 of 120 on the hard buckets,
so the recipe's spread between seeds is large and this is the best of several.

## Task review: core and stress sets

Asked whether every test bucket is a realistic task, we checked each of the 17 held-out buckets
against soaring meteorology (Allen's thermal size and spacing for a given boundary-layer depth,
typical winds aloft) and against what the simulator makes feasible. The full review, with the
sources and a per-bucket table, is `docs/task_review.md`. No bucket has zero thermals; the
thinnest is 0.12 per km².

- **Core (12 buckets, 360 tasks):** boss, dens_2, dens_1, dens_0.5, width_250m, width_450m,
  wind_0, wind_2, wind_4, km_50, km_100, km_200. Realistic skies and tasks.
- **Stress (5 buckets, 150 tasks):** dens_0.25 and dens_0.12 (the task is not shortened for such
  a weak day), width_100m (100 m thermals belong to shallow days with 4 to 9 per km², not 2),
  wind_6 (about 12 m/s aloft with intact columns), km_300 (needs about 12 h of lift with no
  diurnal cycle).

The bucket definitions and seeds do not change, so earlier numbers still compare. Results:

| Agent | Core (of 360) | Stress (of 150) |
|-------|---------------|-----------------|
| scripted pilot | 91 | 1 |
| `cloud_map_agent` | 132 | 8 |
| `cloud_map_agent_course` (PR 9) | 158 | 13 |
| `cloud_map_agent_ft` (PR 10) | 185 | 19 |
| `cloud_map_agent_cap` (PR 12) | 211 | 16 |

`experiments/eval_suite.py --set core|stress` runs each set. This also supersedes the
conclusion of PR 11 (keep #9 as the deployed agent): PR 12's capped potential beats #9 on the
held-out sweep (227 against 171 of 510) and on validation.



## PR 14. Lift-limited turns, airspeed and finite deadlines

The reference is main at `ba01557` and its published capped agent,
`models/cloud_map_agent_cap`. The comparison uses deterministic CPU inference on the same
Mac and the same task seeds. The archived checkpoint in each fine-tune is fixed in advance
at 250,000 steps. The last PPO rollout can extend to 253,952 steps. The comparisons use
`ckpt/model_250000.zip`. Neither simulator nor checkpoint was selected on the test sweep.

**Frozen replay.** Fly the capped agent on both revisions on all 360 core and 150 stress
tasks. Replay the preceding `cloud_map_agent_ft` on the original review seeds 730000–730029
in the boss sky. To isolate the policy input, also fly the capped agent on revised dynamics
with its old ground-relative speed feature in boss, wind_2, wind_4 and width_100m
(30 each). Only the speed feature in each of the four stacked frames is replaced.

**Matched fine-tunes.** Start every arm from the same capped weights and use the same PPO
settings, seeds 0 and 1, four environments, one PyTorch thread and capped wind-aware
potential. The control trains on main. The revised arm trains on this branch. A third arm
uses the revised physics and the historical deadline bootstrap. A fourth uses the revised
physics, terminal deadlines and discounted potential shaping (`--pbrs`). Every trained
policy flies on the revised simulator on the first ten standard test seeds of all 17
buckets (120 core and 50 stress per training seed). The two training seeds share test tasks.

From the revised checkout, set `base` to a clean checkout of `ba01557` and `out` to an
absolute empty results directory. These commands reproduce the matched training settings.

```bash
candidate=$PWD
train_arm() {
    local root=$1 script=$2 name=$3 seed=$4
    shift 4
    (cd "$root" && uv run python "experiments/$script" --out "$out" --name "$name" --seed "$seed" \
        --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course \
        --energy-ld 34 --energy-wind --phi-cap 0 --level currhard \
        --init-model models/cloud_map_agent_cap/model.zip --lr 1e-5 --ent-coef 0 \
        --n-epochs 10 --n-steps 2048 --clip-range 0.2 --eval-level test:boss --timesteps 250000 \
        --eval-every 250000 --eval-episodes 1 --eval-seed-base 25000 --save-evals "$@")
}
for seed in 0 1; do
    train_arm "$base" run.py control "$seed"
    train_arm "$candidate" run.py corrected "$seed"
    train_arm "$candidate" flight_review_deadline_control.py deadline_control "$seed"
    train_arm "$candidate" run.py corrected_pbrs "$seed" --pbrs
done
```

The evaluation driver uses the simulator from `--sim-root`, the policy from `--model`
and the observation/reward config from `--config`. Each bucket defaults to its published
seed block. For example, to reproduce the 30 boss flights of the frozen reference on main:

```bash
uv run python experiments/flight_review_eval.py --sim-root "$base" \
    --model models/cloud_map_agent_cap/model.zip --config models/cloud_map_agent_cap/config.json \
    --bucket boss --episodes 30 --out "$out/eval/base_frozen/boss"
```

Use `--sim-root "$candidate"` for the revised runs, `--ground-speed-feature` for the
input control and `--seed-base 730000` for the review replay. For the matched fine-tunes
use the specified checkpoint, its run directory's `config.json` and `--episodes 10`.
The longer clean retraining comparison runs the README recipe from the general agent
through r3 (1M), f1 (250k) and cap (750k), then evaluates the predetermined cap checkpoint
on the same 510 tasks as the frozen main and revised references.

**Performance selection.** The four revised capped/PBRS warm starts already fixed at
250k were ranked by finishes on 80 validation tasks, with mean progress as the tiebreak.
These were the first ten seeds of each of the eight #12 validation buckets, starting at
100000 + 1000 times the original bucket index. The selected policy was replayed on all
510 test tasks. The ten test tasks per bucket shared with the all-arm comparison also
provide a repeatability check. The controls are included in the performance tables.
The full clean recipe's checkpoint was fixed separately at 750k.

**Flight videos.** Each pair shares the task seed, initial weather layout, map scale
and elapsed-time axis. Green patches are the simulator's thermals. Both panels show
the actual flight until its own finish, landout or deadline. The initial wind and task
match across policies. Subsequent drift depends on altitude history. For each illustrated
case we checked the replay outcome, duration and progress against the scored episode.
Seeds 39016 and 49002 are the lowest revised-only nominal finish and main-only 2 m/s
wind finish respectively. Seed 47002 is the wide-thermal case illustrated in #12.
To regenerate a pair, run `experiments/eval_model.py --trajectories --eval-episodes 1`
on the two specified revisions with that seed, config and level, then run
`experiments/gif.py --a <left-pickle> --b <right-pickle> --seed <seed> --level test:<bucket>
--labels <left> <right> --fps 8 --speed <seconds-per-frame> --bg-every 5 --out <file.gif>`.
The media uses approximately 100 time samples and an end hold.

### Results on the Apple M4

| Fixed policy | Simulator | Core / 360 | Stress / 150 | Core landouts | Core timeouts |
|---|---|---:|---:|---:|---:|
| Published capped policy | Main | 213 | 17 | 136 | 11 |
| Same weights | Revised | 203 | 15 | 147 | 10 |
| Validation-selected warm start | Revised | 208 | 14 | 145 | 7 |
| Clean r3 → f1 → cap chain | Revised | 2 | 3 | 79 | 279 |

On core tasks the warm start gains 54 finishes and loses 49 relative to the frozen policy
on the revised simulator (two-sided exact paired p = 0.694). Relative to the incumbent on
main it gains 49 and loses 54. In 2 m/s wind it recovers from 13/30 to 23/30, while
at one thermal/km² it falls from 8/30 to 3/30 and on the 200 km tasks from 16/30 to 13/30.
On the 154 core tasks both policies finished on the revised simulator, mean task speed
was 34.6 vs 34.4 km/h and positive climb was 35.7 vs 35.8 m per course km.

| Frozen capped policy | Nominal | 2 m/s wind | 4 m/s wind | 100 m thermals |
|---|---:|---:|---:|---:|
| Main | 21 | 23 | 4 | 6 |
| Revised dynamics with historical speed input | 24 | 24 | 3 | 5 |
| Revised dynamics and air-relative speed input | 18 | 13 | 1 | 4 |

The earlier fine-tuned policy went from 20/30 to 16/30 on seeds 730000–730029. The
original review recorded 7,075 above-limit climbing-turn seconds out of 98,603.
This Mac replay exactly reproduced the original flight durations and outcomes on main.
With the corrected controller the same weights exceeded the lift limit on zero of 88,728
climbing-turn seconds and zero of 282,676 total seconds (numerical tolerance 1e−9).
The revised audit used `flight_review_eval.py --audit-lift` with the review seeds.

On the 120 core tasks of the matched training panel, seeds 0 and 1 respectively finished
68 and 63 after main training, 65 and 69 after revised capped training, and 73 and 65
with discounted shaping. The historical-deadline control on revised dynamics produced
the same serialized policy tensors as terminal-deadline training for each seed.
The validation-selected checkpoint was capped seed 1 at 36/80, ahead of capped seed 0 at 34
and the two discounted-shaping seeds at 30 and 31. These are small training-seed samples.

The README chain ran from an empty results directory. Each stage loaded the specified
parent. We verified the archived SB3 timestep at 1M, 250k and 750k. On the same 20 boss
validation tasks, r3 finished 6 at 1M and f1 finished zero at 250k. The final cap checkpoint
finished zero of four periodic validation tasks and 5/510 on the full sweep. This is one
clean training chain on the revised simulator. The matched two-seed main controls above
measure warm-start training. The clean three-stage chain was not repeated on main.

The Mac had an Apple M4, 32 GB of memory, Python 3.13.5, PyTorch 2.9.1, SB3 2.7.1,
Gymnasium 0.29.1, NumPy 2.1.3 and Numba 0.61.0. Training and evaluation used one Torch
thread per process. The clean run used the installed Python interpreter with the README
arguments. Ordinary CLI smoke checks covered both packaged policies, the scripted pilot,
the suite and the long-course evaluator. On boss seed 39000 the packaged warm start
finished in 13,590 seconds and the clean policy landed out at 6,960 seconds, exactly
matching their scored rows.

[All bucket results, paired tests and selection scores](../docs/flight-review-data/scorecard.md) ·
[Episode outcomes](../docs/flight-review-data/episodes.csv) ·
[Matched flight videos](../docs/media/flight_review) ·
[Weights and configs](../models/README.md#pr-14-performance-candidates)

## Frozen-policy generalization review, December 12, 2026

On commit `99ceb15`, the fine-tuned checkpoint (`cloud_map_agent_ft`, o22 seed 0 at 500k)
finished 20/30 fresh boss tasks. The default scripted pilot finished 3/30 on the same seeds.
The agent alone finished 18, the script alone finished one, and both finished two. The
agent landed out seven times and timed out three times, using the terminal state and the
vector environment's timeout flag. Mean progress was 87.0% for the agent and 56.5% for the
script. The Wilson 95% interval for the agent's completion rate on this distribution is
49–81%. The existing workstation sweep also recorded 20/30 on its separate boss seeds.

All comparisons below used seeds 730000–730029 and deterministic actions. Each intervention
started from the published policy and changed one input or task setting. Model selection
was complete before this evaluation. A smoke replay on the original seeds 39000–39001
finished 2/2. Runtime was macOS arm64, Python 3.13.5, PyTorch 2.9.1, SB3 2.7.1 and NumPy 2.1.3.

| Boss condition | Finished | Mean progress | Only standard / only variant |
|---|---:|---:|---:|
| Published observation and task | 20/30 | 87.0% | — |
| Filter and add noise to the climb-rate input | 16/30 | 83.4% | 11 / 7 |
| Shift all cloud cues by half the field width | 25/30 | 93.2% | 1 / 6 |
| Reverse the order of the turnpoints | 21/30 | 90.7% | 5 / 6 |

The climb-rate probe replaced the raw vertical velocity in all four policy frames. It
used the same first-order filter coefficient as the simulated netto vario (`1/3` per
second) and independent Gaussian noise (0.15 m/s, NumPy seed `[episode_seed, 734]`).
Height, netto vario and physics followed the published configuration. The cloud probe
translated every cue in the wrapped field while preserving the weather, cue strengths,
count and spacing. Correct cloud locations showed no completion advantage on this
dense-sky sample. The paired two-sided exact tests give p = 0.48 for the climb sensor
and p = 0.125 for the cloud shift. The direction and size of either effect are uncertain.
Reversing the task changed 25 courses with multiple turnpoints. The standard policy
finished 16 of those and finished 17 in reverse order.

The flight-envelope diagnostic recorded the inputs of every dynamics step and returned
the original step result. Required lift coefficient was computed before clamping, using
the kernel's airspeed, density, wing area, mass and updated bank. Required lift exceeded
`CL_MAX = 1.5` on 10,198 of 291,553 seconds (3.5%), including 7,075 of 98,603 climbing-turn
seconds (7.2%, using the suite's 15° bank and 0.3 m/s climb thresholds). All 30 flights
crossed the limit at least once. Peak required lift coefficient was 2.23. The completion
cost of enforcing the limit remains unmeasured.

From the repository root, equivalent replay commands are:

```bash
out=experiments/results/review_2026_12_12
python experiments/eval_model.py --model models/cloud_map_agent_ft/model.zip \
    --config models/cloud_map_agent_ft/config.json --level test:boss \
    --eval-episodes 2 --eval-seed-base 39000 --out "$out/ft-replay"
python experiments/eval_model.py --model models/cloud_map_agent_ft/model.zip \
    --config models/cloud_map_agent_ft/config.json --level test:boss \
    --eval-episodes 30 --eval-seed-base 730000 --out "$out/standard"
python experiments/pilot_eval.py --level test:boss --eval-episodes 30 \
    --eval-seed-base 730000 --out "$out/pilot-fresh"
```

The local results directory holds the per-seed comparison in `episodes.csv` and the
four diagnostic drivers. Run each with `python "$out/<driver>.py" 730000 30`. The review
ran the same seeds in four batches starting at 730000, 730008, 730016 and 730023 with
8, 8, 7 and 7 episodes respectively. The drivers are `check_policy` (published policy
with lift instrumentation), `sensor_probe`, `cloud_probe` and `course_probe`.

## Consolidated aircraft and paired release benchmark

The completion profile uses the eight-frame checkpoint from PR 17 and route guidance from PR 15.
PR 14 supplies the lift-limited turn, airspeed, terminal deadline, explicit terminal outcome and reward-config fixes.
The clearance-trained four-frame alternative and independent flight scorer come from PR 16.
PR 18 combined the eight-frame weights and guidance on the earlier aircraft. Its 241/360 score
belongs to that simulator revision.

The release smoke run used a clean Python 3.13.5 environment on macOS arm64. The full suite passed
96 tests. A 16-step PPO smoke run widened the capped parent to eight frames and saved reloadable
checkpoints. The paired runner completed 38 launches (first seed of each core and shifted condition,
completion and cruise). The full-run command is in the project README. Training and held-out
selection blocks from the original studies remain distinct.

### Full release rerun on merged main

The frozen profiles flew 9,352 episodes on revision `a668eb784a85185131d6c76e603ed1f79a7a5484`.
The completion pilot finished 227/360 core tasks with 205 reserve finishes and 95/210 shifted tasks
with 88 reserve finishes. The clearance-trained pilot finished 220/360 and
92/210. Flight-level rows, case selection, paired results and exact
benchmark and replay commands are in the [release scorecard](../docs/benchmark/latest/README.md).
All 48 no-lift launches were landouts. No weights were updated during the evaluation.

The separate 510-flight PR 18 replay on the same Mac produced 248/360 physical core finishes and 14/150 stress finishes. The [matched comparison](../docs/benchmark/latest/README.md#why-the-previous-release-scored-higher) records native finish credits, physical outcomes and every changed seed.

### Six completed flights from the release benchmark

The README gallery replays the frozen eight-frame `completion` pilot with route guidance on six
benchmark seeds: 39003, 54011, 50002, 4904008, 5500002 and 7500006. Each is the successful
flight nearest the median finish time for its condition, with the lower seed breaking a tie.
The six flights crossed all required turnpoints and finished within their original deadlines.
[Scored rows](../docs/media/completion/cases.json) · [Gallery reproduction command](../docs/benchmark/latest/README.md#reproduce)

### Solo flight replays across thermal densities

Replayed the frozen completion pilot on the three core density buckets and refreshed the six
previous solo replays using the same checkpoint. The density buckets produced 1/30, 10/30 and
23/30 finishes at 0.5, 1 and 2 thermals/km² respectively. The example seeds are 42018, 41016
and 40008. All nine examples use the stored release scores. The renderer reads the live column
positions, radii, strengths, wind drift and cloud cues from the simulator at each animation frame.
[Gallery command](../docs/benchmark/latest/README.md#reproduce) · [Scored cases](../docs/media/completion/cases.json)

### Full-circuit thermal replays

The same nine completion flights were replayed against their stored benchmark rows. The map bounds
and orientation are fixed for the whole flight and include the entire route, flown track and waypoint
cylinders. Thermal centres use the recorded wind displacement on every displayed frame, with periodic
copies at map edges. Changing-sky cases use the live column strengths. The 20 fps replay samples
more frequently in stronger winds to keep neighbouring frames close in ground coordinates.
[Gallery and scored cases](../README.md#watch-the-completion-pilot-fly)

## Generalist pilot review, 13 December 2026

Local diagnostic on `codex/generalist-pilot-review` from `bf6bf60`. Windows, Python 3.12.8,
Torch 2.6.0+cu124, Stable-Baselines3 2.9.0a2, Gymnasium 1.4.0, NumPy 2.5.5 and Numba 0.68.1.
Deterministic CPU inference with one Torch thread. Both frozen packaged pilots used route
guidance. No training, checkpoint selection or release scoring.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
uv run python docs/generalist-review/replay.py
uv run python docs/generalist-review/replay.py --motion
```

The default output is `experiments/results/generalist-review/`. Supply the same fresh
`--out` directory to both commands for another run. Each refuses to overwrite its own CSV.
Each family used its listed base seed and the next two integers. The motion pass repeated
only the base seed for each pilot. Reserve these cases for development.

| Level | Sky | Base seed | Completion finishes | Cruise finishes |
|---|---|---:|---:|---:|
| test:boss | reference | 82131000 | 3/3 | 3/3 |
| night:many | shifted | 82132000 | 0/3 | 2/3 |
| night:sparse | shifted | 82133000 | 1/3 | 2/3 |
| night:wind | shifted | 82134000 | 1/3 | 2/3 |

All other outcomes were landouts. Four completion and seven cruise finishes held the 300 m
reserve. All 12 starting fingerprints matched across pilots. All eight repeats matched the
original records on shared fields. The [review](../docs/generalist-review/README.md) gives the
measurement definitions, individual cases and limits of this small sample.

## Paired flight behavior and roll control

13 December 2026 on `codex/flight-behavior-smooth-control`, based on `0e29c9a`. Frozen
Completion and Cruise with route guidance. Original, 50% previous bank target and a
two-second hold of both commands. [Report, replays and scores](../docs/roll-study/README.md).
No training, selection of weights or change to either default pilot.

Six shifted families, 20 starts per family. Base seed 83110000 plus 10000 per family in
ordinary/sparse/wind/narrow/many/combined order. Walk forward until the next required
turnpoint count is reached using only the sampler. The [manifest](../docs/roll-study/manifest.json)
lists all 120 accepted seeds, input hashes and versions. Keep these as development seeds.
Windows, one Torch thread per worker. A local 3,000-call batch-one timing of deterministic
Completion prediction on a zero observation after 100 warm-up calls measured 266 µs CPU
and 1,420 µs CUDA on an RTX 4070. We used the CPU for scoring.

From the repository root in a fresh checkout with the study dependencies installed, run

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMBA_NUM_THREADS = "1"
uv run python experiments/roll_study.py --smoke --jobs 20 --out experiments/results/roll-study
uv run python experiments/roll_study.py --jobs 22
uv run python experiments/roll_analysis.py --repeat experiments/results/roll-study
uv run python experiments/roll_scorecard.py
uv run python experiments/roll_replays.py
```

The full screen used a separate directory and reran all 12 smoke starts. It took 558 s for
720 flights on this machine. All 72 repeated records matched, including the traces. The
baseline audit agreed with the uninstrumented benchmark on the first start for each agent.
Raw archives and turn events stay under ignored `experiments/results/roll-screen/`.
The original, filter and hold finished 34/34/29 of 120 for Completion and 29/28/29 for
Cruise respectively. All six failed every narrow-lift course. The bank filter cut
bank travel on every paired flight but increased paired completion time. Neither
treatment qualified for promotion. Four-second reversals and heading-window tests
were added for sensitivity analysis. Paired bootstrap seed 94031.

## Adaptive bank response · 2026-12-13

Branch `codex/phase-aware-bank` from ea84684. See the [report, scorecard and replays](../docs/phase-bank/README.md)
and [frozen input manifest](../docs/phase-bank/manifest.json). Both pilots used their existing
networks and guidance. One Torch thread per CPU worker. Commands shown with the project interpreter.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
uv run python experiments/phase_study.py --jobs 22
uv run python experiments/phase_drills.py
uv run python experiments/phase_drills.py --sweep
uv run python experiments/phase_analysis.py
uv run python experiments/phase_intervals.py
uv run python experiments/phase_replays.py
```

Development starts used base 83110000, changing 84110000 and shifted 85110000, with
10000 between families and task-only sampling for waypoint counts. The first four
previous control records matched exactly on rerun. Reused 476 other records and flew
1204 new courses, including all 720 qualification flights. For a clean rebuild use
`--rerun-controls` on the course command in a fresh checkout. Paired bootstrap seed
94032, 20000 draws. Drill seeds 86110000–86110079 for 480 initial trials and
86110000–86110039 at each of five radii for 1200 sweep trials, repeating the 100 m cases.

Development finishes per 120 in original / fixed / adaptive / light order were
34 / 34 / 26 / 29 for Completion and 29 / 28 / 40 / 38 for Cruise. Held-out
original / fixed / adaptive finishes were 64 / 54 / 64 for Completion and 57 / 65 / 61
for Cruise. Adaptive Completion reduced rapid reversals by 75% but lost four sparse
finishes on balance. Every controller failed every 100 m capture drill. Fixed Cruise
took 6.9% more time than original Completion on their 54 shared finishes. No replacement
cleared both panels' completion and reserve thresholds. Keep original Completion.

## Adaptive PPO and thermal centering · 2026-12-13

Branch `codex/train-adaptive-flight` from 1aee40b. Full [report](../docs/train-flight/README.md),
[training records](../docs/train-flight/training.json), [main manifest](../docs/train-flight/manifest.json)
and [confirmation manifest](../docs/train-flight/confirmation.json). Run from a clean checkout using the project interpreter.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
uv run python experiments/flight_train.py
uv run python experiments/flight_eval.py
uv run python experiments/flight_drills.py
uv run python experiments/flight_tracking.py
uv run python experiments/flight_scores.py
uv run python experiments/flight_visuals.py thermal
uv run python experiments/flight_visuals.py course
uv run python experiments/flight_assist.py
uv run python experiments/flight_assist_score.py
uv run python experiments/flight_card.py
uv run python experiments/flight_confirm.py
uv run python experiments/flight_confirm_score.py
```

Completion parent, standard and adaptive training seeds 87110000, 87120000 and 87130000,
131072 steps each. No checkpoint selection. Training code snapshot cb72ca5. Corrected
the unused PPO episode counter using the six saved, unsaturated episode buffers.
First course bases 88110000 and 89110000 with 10000 between families. Matched drills used
90110000–90110039 for the privileged reference, 91110000–91110023 for task context and
92110000–92110039 for the instrument-only tracker. Each block reused the same approach
seeds across its treatments. Extra narrow courses used base 93110000. Independent
confirmation bases 94110000 and 95110000. Exact accepted course seeds in the manifests.
Bootstrap 94033 for the training averages and 94032 for pairwise comparisons, 20000 draws.

Adaptive fine-tuning averaged 58/120 vs 54 original and 58 standard with adaptive deployment.
All three adaptive fine-tunes missed all forty 100 m encounters. The centering tracker
captured 32/40. It achieved 73/120 original-panel finishes but lost time on shared finishes
and made zero of 40 extra narrow-lift finishes. The first assist analysis lacked the paired
speed field. Recomputed it from audited course length and duration and reran scoring.

Independent 120-start confirmation finished 54 (50 reserve) original, 64 (60)
tracker and 66 (63) tracker plus adaptive. No timeouts. The combined pilot cut
reversals by 76% and took 9.4% longer on 48 shared finishes. Both panels cleared
the behavior thresholds. Promote as the opt-in research baseline and keep the
packaged default unchanged. Replay with `uv run python experiments/fly_hybrid.py --compare`
on seed 94150018. Raw files and checkpoints stay under ignored experiment results.

## Energy-aware departure and cross-country planning · 2026-12-13

Branch `codex/energy-departure-planning` from 684131b. [Study report and replays](../docs/energy/README.md),
[course manifest](../docs/energy/manifest.json), [route-only extension](../docs/energy/extension/manifest.json)
and [follow-up experiment design](../docs/energy/flight-computer.md). Commands use the project environment.

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
uv run python experiments/energy_study.py --jobs 22
uv run python experiments/energy_drills.py
uv run python experiments/energy_replay.py --stage development --jobs 5
uv run python experiments/energy_replay.py --stage confirmation --jobs 16
uv run python experiments/energy_scores.py
uv run python experiments/energy_extension.py --jobs 17
uv run python experiments/energy_validation.py
uv run python experiments/energy_visuals.py
uv run python experiments/energy_drill_plot.py
uv run python experiments/energy_events.py
uv run python experiments/fly_energy.py --level night:many --sky changing --seed 96150025
```

Development bases 94110000 and 95110000, fresh bases 96110000 and 97110000. Each family
starts 10000 later. Exact accepted task seeds in the manifests. Drills 98110000–98110023
repeated across matched scenarios. Regression test 99110000. Paired bootstrap seeds
94032 and 94034 with 20000 draws. The five-way screen used the same frozen Completion
weights and 1 Hz Hybrid controller. Reused 118 baseline records and reproduced two exactly.
The first logger at 0852f6e lost mode labels at terminal auto-reset. Captured metadata before
reset and replayed all 1200 sets of network requests through the physics, audit and controllers.
All populated original arrays matched. Regression test added.

Combined ranked best on development deadline fraction but had 69/120 fresh finishes vs
73 for Hybrid, with one timeout. Departure alone also finished 69. Cloud detours finished
66. Route planning matched every finish and reserve flag. Added 102 new courses per panel
(bases 100110000 and 101110000) because paired binary intervals collapsed at zero.
Across 324 non-development starts both Hybrid and Route plan had 192 finishes and
178 reserve finishes. Route plan saved 2.74% paired time but arrived 62.6 m lower.
Promote only the opt-in route plan as the next simulation baseline. The first-decision,
drill and course plots are generated from the recorded data. Research proposal only for
the flight-computer and pilot-response studies.

## 2026-12-13 · Flight computer and simulated response

Local main fast-forwarded through 91bd2e7, preserving all five earlier studies. Research
branch codex/flight-computer-trials, implementation 1fd082e. [Results](../docs/flight-computer/README.md)
and [methods and full commands](../docs/flight-computer/methods.md). No aircraft or live equipment.
From the root run Python on each script under experiments in this order, with one numerical
thread per worker. The actual evaluation pools used 7 workers for hardware and 14 for screen,
equivalent to the CLI commands below.

```
python experiments/fc_sources.py
python experiments/fc_train.py
python experiments/fc_eval.py hardware
python experiments/fc_eval.py screen
python experiments/fc_filters.py
python experiments/fc_center.py
python experiments/fc_legs.py
python experiments/fc_choice.py 9
python experiments/fc_confirm.py
python experiments/fc_followup.py
python experiments/fc_score.py hardware screen confirm advice
python experiments/fc_explorer.py
python experiments/fc_visuals.py center branches scorecard replay
```

Seeds 108110000 through 108150000 in 10000 increments, 65536 steps each on shifted currhard.
Three matched seeds for ten masks, two more each for base and no_center. Course bases 110110000
and 111110000 for screening, 112110000 and 113110000 for sensor and speed, 114110000 and
115110000 for confirmation. Encounter seeds 116110000 to 116110239, fixed leg RNG 117110000.
Filters and decision forks reuse the energy study's disjoint source blocks. The first attempted
launch of the decision runner preceded creation of its file. The completed fc_choice runner
verified 127 unchanged continuations exactly. Full immediate departure lost eight finishes and
rescued three in 63 eligible extension cases. An extra turn lost six and rescued three. The
learned adviser saved one but did not demonstrate a reliable deadline improvement.
All three centering methods captured 77/192 nonblank encounters. The short fine-tune with
every feature scored worse than the matched extra-training control on screening.

Fresh confirmation used the median pilots 108150000-base and 108130000-no_center.
Route had 75 finishes and 70 reserve finishes. The instrument policy had 78 and 73 but
took 3.54% longer and circled 3.54 minutes more on shared finishes. Neither panel cleared
the paired endpoint gates. The no-cloud and cautious MacCready diagnostics finished only
64 and 66 courses respectively. Retain Route, keep experiments on this branch. All 135
tests and Ruff passed. The offline explorer was checked over all 252 selections.

## 2026-12-13 · Autonomous instrument pipeline

Research branch codex/autonomous-pilot-inputs. Added a data-only panel and per-episode
calculators. The unassisted policy owns bank and speed throughout training and evaluation.
[Methods and scores](../docs/autonomous/README.md). Run from the root with one torch thread per worker.

```sh
python experiments/autonomous.py compare --name cockpit-v1 --groups none all sensors+filter+performance --workers 15
python experiments/check_autonomous.py experiments/results/autonomous/cockpit-v1/flights-122110000-1.csv
```

Training seeds 121110000, 121120000 and 121130000, 65,536 steps per model. One course per
family at each of 122110000 changing and 123110000 shifted. Basic inputs and the three-group
mask each finished 19/36, all four groups 17/36. No consistent performance gain. No promotion.
11,510 command pairs matched exactly through physics on three full replays. All 141 tests passed.

## 2026-12-13 · Full-budget autonomous PPO and README flights

Ran four 1,507,328-step recipes on shared training seed 130110000. One Torch thread per
worker. Changing and shifted validation bases 131110000 and 132110000, held-out bases
133110000 and 134110000, gallery bases 136110000 + 10000 × index. The wide sweep used
the repository catalogue seeds with [documented adaptations](../docs/full-pilot/protocol.md).
The diagnostic snapshots ran during training. The independent reference flights also ran
in parallel. Commands below are shown in reproducible order.

```sh
python experiments/full_pilot_train.py
python experiments/pilot_learning_curve.py --step 262144
python experiments/pilot_learning_curve.py --step 524288
python experiments/pilot_learning_curve.py --step 1048576
python experiments/full_pilot_bench.py references --workers 5
python experiments/full_pilot_bench.py select --workers 19
python experiments/pilot_learning_curve.py
python experiments/full_pilot_bench.py test --workers 19
python experiments/full_pilot_bench.py gallery --workers 19
python experiments/full_pilot_bench.py sweep --workers 19
python experiments/autonomous_replays.py --workers 3
python experiments/full_pilot_report.py
python experiments/full_pilot_bench.py fly --level night:ordinary --sky changing --seed 139110000
python -m pytest -q
ruff check .
```

The basic continuation finished 20/36 validation courses and won on deadline cost.
Navigation finished 17/36 and all calculations 16/36. The random-start policy landed out
on every validation task. On 120 held-out launches, the winner finished 61 with 51 above
the reserve throughout. Its sensor-matched parent finished 57 with 54 above reserve.
Hybrid + Route finished 73 with 67 above reserve. No release change. The 2,338-start
catalogue included just two stress finishes and no false finishes in the no-lift control.
The separate gallery yielded 102/270 finishes. Regenerated all nine replays after fixing
a long-circuit label and marking the finish cylinder. The CLI smoke flight completed all
three points in 9,051 seconds. The first report check rejected 12 launches because pandas interpreted the literal
panel name `null` as missing. Preserved the label on import, added a regression check and
verified all flight sets without changing any scores. All 148 tests passed.

[Full study, limitations and flight data](../docs/full-pilot/README.md) · [Packaged weights](../models/autonomous_pilot/)

## 2026-12-13 · Thermal acquisition, centering and departure

Continued the frozen autonomous pilot at f1fbe4e with three training seeds (141110000,
141120000, 141130000) per recipe, 262,144 steps each. One Torch thread per worker.
Practice, acquisition, centering, departure and combined ran on the same curriculum.
Validation used 142110000 and 143110000 as bases, then the locked checkpoint set flew
144110000 and 145110000 test panels. Bootstrap seed 146110000. Visualization launches
144140021 and 145150024 are scored examples from the test, chosen after the decision.

```sh
python experiments/thermal_skills.py --workers 15
python experiments/thermal_eval.py both --workers 19
python experiments/thermal_departures.py --workers 4
python experiments/thermal_departures.py --verify
python experiments/thermal_report.py
python experiments/thermal_visuals.py --workers 6 --replay
python experiments/thermal_report.py
python experiments/eval_model.py --level night:ordinary --eval-episodes 1 --eval-seed-base 139110000 --trajectories --out experiments/results/thermal-skills/cli
python experiments/eval_suite.py --buckets boss --episodes 1 --jobs 1 --out experiments/results/thermal-skills/suite
python experiments/eval_model.py --agent completion --eval-episodes 1 --level test:boss --out experiments/results/thermal-skills/assisted
python -m pytest -q
ruff check .
```

The nominated centering recipe averaged 57.7 finishes per 120 against 61 for the
baseline. Practice and departure averaged 59, combined 56.7, acquisition 53. None
earned promotion. The baseline stayed above 300 m on 57 finishes. Departure saved
3.29 minutes circling on 152 shared finish pairs but did not improve reserve outcomes.
The secondary analysis of 480 replays grouped turns interrupted by brief roll corrections.
Results and all 384 validation and 1,920 test flights are in the
[thermal skills report](../docs/thermal-skills/README.md).

Made the existing autonomous pilot the standard evaluation default. The initial CLI
smoke test exposed an incompatible sensor override on NightTasks. Preserving its
built-in sensors reproduced the reference 9,051-second finish. The suite and explicit
completion smoke flights ran to landout. All 156 tests passed.

## 2026-12-13 · Curriculum, weak lift and altitude buffer

From 16320b4, fine-tuned the existing autonomous checkpoint for 262,144 steps per run
on training seeds 151110000, 151120000 and 151130000. One Torch thread per worker.
Practice, mixed, staged, weak-turn cost, altitude buffer and both reward terms
shared the same actor, critic initialization and observations. Normal launches
used validation bases 152110000 and 153110000, test bases 154110000 and 155110000.
Paired bootstrap seed 156110000. Extra joint check on 157110000 and 158110000.
The four replay pairs use scored test seeds 155130010, 155120004, 155160011 and
155110007. We selected illustrations after scoring.

```sh
python experiments/reserve_train.py --workers 18
python experiments/reserve_eval.py both --workers 20
python experiments/reserve_report.py
python experiments/reserve_visuals.py --replay --examples weak reserve shifted
python experiments/reserve_followup.py --workers 20
python experiments/reserve_visuals.py --replay --examples joint
python experiments/reserve_report.py
python -m pytest -q
ruff check .
```

Mixed training won validation among interventions but failed the preregistered
reserve and speed checks. Practice, staged, weak and reserve each averaged fewer
finishes than the baseline. Joint averaged 68.3 versus 64 on the main test, then
58.7 versus 61 on new launches. It spent more time turning weakly at altitude
and more time below 300 m in both comparisons. No change to the packaged model.
All 163 tests passed. [Results, caveats and synchronized comparisons](../docs/reserve-study/README.md)

## Counterfactual thermal decisions

On codex/counterfactual-thermal-flights from 8a959ca, protocol 2592301.
Training seeds 165110000, 165120000 and 165130000. Balanced sampler bases
161110000 (teaching), 163110000 (diagnostic), 166110000 (validation) and
168110000 (test), adding 1000000 for shifted. Bootstrap seed 156110000.
Replays 163110004, 168160034 and 169160010. The two initial teaching smoke
cases were regenerated with the final sample stride. Restart diagnostics were
added after training and do not affect selection.

```sh
python experiments/fork_flights.py teach --workers 20
python experiments/fork_flights.py probe --workers 8
python experiments/fork_train.py --workers 12
python experiments/fork_eval.py both --workers 20
python experiments/fork_report.py --diagnostic-only
python experiments/fork_transfer.py --workers 4
python experiments/fork_report.py
python experiments/fork_visuals.py --replay
python experiments/fork_report.py
python -m pytest -q
ruff check .
```

No promotion. Baseline 64/120 finishes and 58 reserve. The 2-minute nominee
averaged 55.7 and 50.3, failing ten of twelve criteria. Eight-minute labels
averaged 57 finishes and more circling. Learned preferences averaged 53.3.
Extra PPO alone averaged 57. All 169 tests passed and Ruff passed.
[Scorecards, decision and verified replays](../docs/fork-flights/README.md)

## 2026-12-13 · Cockpit observations, uncertain wind and Florida transfer

Branch `codex/realistic-cockpit-maccready`. Freeze the existing autonomous PPO,
its actions, weather families, reward and training budget per continuation.
The [protocol](../docs/cockpit-study/protocol.md) covers 21 continuation jobs.
The [exploratory follow-up](../docs/cockpit-study/extra-protocol.md) adds six
after primary selection. No action overrides. Training seeds 171110000,
171120000 and 171130000, each 262,144 steps per method. One Torch thread per
CPU worker. The nine methods used 7,077,888 transitions. Validation base
172110000, test 174110000, MC stress 176110000, each with +1000000 for shifted
weather. Paired bootstrap seed 156110000, 6,000 draws. See the [manifest](../docs/cockpit-study/manifest.json)
for actual starts and byte hashes from the Windows working tree. Git line
ending conversion can change those hashes. Keep each run's local caches
with its original sources or rerun from a clean output directory.

```sh
python experiments/cockpit_replay.py --log experiments/results/cockpit-study/capture02/xcsoar.log
python experiments/cockpit_replay.py
python experiments/cockpit_polar.py --binary experiments/results/cockpit-study/cockpit_reference.exe
python experiments/cockpit_train.py --workers 21
python experiments/cockpit_eval.py both --workers 20
python experiments/cockpit_stress.py --workers 4
python experiments/cockpit_extra.py --workers 6
python experiments/cockpit_filtercheck.py
python experiments/flight_archive.py --download
python experiments/flight_archive_weather.py
python experiments/flight_archive.py --weather
python experiments/flight_archive_report.py
python experiments/realism_wind.py
python experiments/realism_flights.py
python experiments/realism_report.py
python experiments/cockpit_transfer.py --workers 2
python experiments/cockpit_report.py
python experiments/cockpit_visuals.py --replay --plots scores shared shifted
python experiments/cockpit_visuals.py --plots polar uncertainty
python experiments/cockpit_dashboard.py
python experiments/cockpit_report.py
python -m pytest -q
ruff check .
```

Archive and atmosphere work ran in parallel. See the [weather setup](../docs/flight-archive/README.md)
for local decoder dependencies and the [instrument notes](../docs/cockpit-study/instruments.md)
for the native reference build and isolated simulator capture. Replay without
the log flag and polar verification without the binary use tracked fixtures.
For throughput 15 additional workers scored the last 480 follow-up test jobs
using the same frozen scoring function and cache. The six-worker command
alone runs the full grid. Raw weights, local profile and downloads stay ignored.

The disposable XCSoar profile initially stopped at first-run setup. After
simulator-only approval the relative IGC path failed. An absolute path to the
relocated fixture worked. Only 32/87 samples had airspeed and none had vario.
The synthetic recorder now serializes NumPy pixels as native numbers. The
native polar check agreed on 360 cases. Correcting the MC sensitivity diagnostic
to include the 20 m/s floor and valid targets gave V a 0.064 m/s absolute
response to a 10.57 m/s target shift. No policy or flight record changed.

V averaged 64/120 finishes and 58.3 reserve versus 63 and 57 for the baseline.
The locked seed scored 62 and 58, elapsed time across shared finishes rose
2.44% and nine gates failed. Simple wind fusion RMSE 1.00 m/s fell to 0.50
with an EKF, but the EKF and stochastic variants averaged only 56 and 55
finishes. No promotion. All 4,368 validation and test flights shared matched
launch fingerprints within each course. Additional diagnostics include 288
MC flights, 12 estimator tracks and 120 transfer flights.

Wind resampling seed 182220008. Atmosphere windows used 182230000 + 100 ×
calendar index + replicate. The [weather fit](../docs/realism/README.md)
improved two test days and worsened validation. Keep the new environment
opt-in. The first transfer audit found missing vertical gust telemetry.
Logging the applied gust fixed energy accounting. All 184 simulated windows
reproduced byte for byte. On the full transfer tasks (183110000 + 100 × day
index + replicate), V and baseline tied at 10/24 finishes with six versus
seven reserve. Exclude ignored dependency trees from pytest collection.
195 tests passed and Ruff passed.

[Results, paired intervals and interactive replays](../docs/cockpit-study/README.md)

## 2026-12-14 · Predictive training and solver imitation

Local branch `codex/predictive-cockpit-training` retains the flight computer
study and packaged pilot. [Protocol](../docs/predictive/protocol.md) and
[comparison](../docs/predictive/README.md). All twelve continuations received
107 features per frame, eight frames, the same reward and synthetic clouds.
Four methods crossed solver pretraining with a shared actor prediction loss.
Detached prediction heads provided controls. The solver was never in command.

Teacher launches 191110000, independent probes 193110000, validation
196110000, test 198110000 and MC stress 200110000, with +1000000 for
shifted panels. Six task families, 6/2/3/10/1 launches per family per
panel. Training seeds 195110000, 195120000, 195130000. 262144 PPO steps
per run. Bootstrap seeds 156110000 for paired test outcomes and 204110000
for the exploratory acquisition analysis. Transfer launches 202110000 +
100 × day index + replicate. The two historical backgrounds were fixed.
One CPU Torch thread per worker, GPU for batched held-out probes.

```sh
python experiments/predict_data.py --workers 18
python experiments/predict_train.py --workers 12
python experiments/predict_probe.py --histories --workers 7
python experiments/predict_eval.py --workers 20
python experiments/predict_probe.py
python experiments/predict_context.py
python experiments/predict_acquisition.py
python experiments/predict_transfer.py --workers 4
python experiments/predict_report.py
python experiments/predict_charts.py
python experiments/predict_replay.py --replay
python experiments/predict_report.py
python -m pytest -q
ruff check .
```

96 parent flights produced 75624 teaching and 27334 diagnostic samples.
Solver imitation affected 25366 teaching snapshots. Combined shifted
its mean command by +1.507 m/s versus +0.023 for cockpit PPO when MC
rose from zero to three on 9211 eligible fixed histories. It retained
+0.924 m/s below 600 m. Prediction improved lift scores in sustained
turns. The quiet-cruise interval included no gain.

Completed 468 validation, 1560 test, 192 stress and 120 transfer flights.
Validation locked combined, seed 195110000. The representative finished
64/120 with 59 reserve versus the baseline's 69 and 67. Combined lost
7.22 percentage points of reserve finishes across seeds and failed eight
of twelve checks despite taking 5.60% less time on shared finishes.
Solver alone averaged 64.3 and 56.3. Prediction alone averaged 66.7 and
60.7 with the lowest test cost. Extra cockpit PPO averaged 65.3 and 58.
No promotion or substitution. Transfer gave combined one more finish but
one fewer reserve finish on 24 simulated starts. Replay cases 198160005
and 199120017 each matched five original scored flights. The first
Chrome screenshot check ran before the image was written. The completed
render was verified and the course labels clarified. 206 tests passed.

## 2026-12-14 · Task feasibility and preflight selection audit

Branch `codex/task-feasibility-audit`. Reused six test grids for the exact
packaged checkpoint (bases 133110000, 144110000, 154110000, 168110000,
174110000, 198110000, shifted +1000000). All 720 seeds and launch
fingerprints are distinct. No training or promotion. Forecast noise seed
205110000. The altitude cutoff ended 338 flights, timeouts zero. The
480 primary and 120 cue-only reruns use the 120 predictive test seeds.
Use the exact [case list](../docs/feasibility/cases.csv) and lock files.
One CPU Torch thread per worker.

```sh
python experiments/feasibility_flights.py --workers 20
python experiments/feasibility_report.py --partial
python experiments/feasibility_cues.py --workers 20
python experiments/feasibility_report.py
python -m pytest -q
ruff check .
```

The baseline finished 69/120 with 67 reserve. Shortening produced 79/74,
wider lift 102/98, both 104/100, Hybrid + Route 76/70 and idealized cloud
cues 66/60. Marking every source failed to improve the frozen pilot.
At least 26 of its 51 misses were completed by another pilot on the
original course and weather. No impossibility claim for the remaining
25. The post-hoc forecast proxy ranks offers across studies. It is not
a cockpit decision rule. Archived GPS endpoint counts describe returns
only. Raw tracks and simulation caches remain ignored. 210 tests passed.
[Methods, outcomes and limitations](../docs/feasibility/README.md)

## Six-phase day and controller study

On `codex/soaring-day-pipeline`, from `7def0bf`. Study code frozen at
`2c27d29`. [Report, paired scores and visual comparisons](../docs/day-study/README.md).
No release policy, historical test or guidance was changed.

PowerShell from the project root in the synced development environment.
For a repeat, set a new alphanumeric run name as below. This writes the
new checkpoints and report under ignored `experiments/results/daystudy/<run>/`.
The original study used the default paths. Run the controls first to
initialize the two weather extracts. The final report pass hashes the plots.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\experiments"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:SOARING_DAY_RUN = "replicate01"
python experiments/day_eval.py controls --workers 18
python experiments/day_plan.py
python experiments/day_train.py --smoke
python experiments/day_train.py --workers 21
python experiments/day_eval.py validation --workers 18
python experiments/day_eval.py test --workers 18
python experiments/day_extensions.py --workers 6
python experiments/day_transfer.py --workers 10
python experiments/day_recheck.py --workers 12
python experiments/day_pipeline.py --workers 4
python experiments/day_report.py
python experiments/day_visual.py
python experiments/day_report.py
python -m pytest -q --tb=short
ruff check .
```

Weather dates retain archive splits 7/1/2. Development, validation and
test start at 311000000, 312000000 and 313000000, adding 100 per date
and 0–5, 0–7 and 0–11 within date, respectively. Paired declarations
are 33 and 60 km at 18 and 19 UTC. No test learning. Train 321000000,
322000000 and 323000000 plus episode index. Calibration 331000000 +
1000 × date index + 0–7. Original-family transfer 341000000 +
10000 × sky + 100 × family + 0–3. The compact stress check reuses the
early long scenarios. The fixed planner requested one late test scenario
at 313000106, scored separately for all 24 checkpoints. Visuals show
scored cases 313000000 and 313000100, chosen for opposite outcomes.

24 runs of 131072 nominal seconds on the same frozen neural motor.
PPO and SAC with both changes tied at 98/144 finishes on the primary
panel. Balanced replay SAC scored 95/144 with 71 reserve finishes versus
81/144 and 51 reserve for the repeated baseline. Its validation median
finished 31/48 on original families versus 25/48, but all three seeds
lost on the shallow validation date. Hold promotion. TD3, recurrence,
recovery starts and the slower manager did not show a consistent advantage.
The preflight model overpredicted finish probability. Wider lift at
constant modeled flux did not improve completion. Joint compact weather
reduced proxy error but retained long, tight climbs.

A diversion test incorrectly assumed the random initial offset always lay
within a 500 m cylinder. Corrected it to check actual position for four
starts. A multiprocessing replay-class warning was fixed by explicit
restoration. All 384 affected scored flights reproduced. Final suite
223 passed, Ruff clean. Training and test seeds were never used to tune
the fixed preflight model.

## Consolidated pilot interfaces

Keep autonomous PPO as the release. Package only the balanced-replay SAC
validation representative (323000000) as the opt-in cockpit adjustment.
The other learned policies remain recipes and results. The separate
solver, EKF, weather variants and planning ablations remain research tools.
[Current commands](README.md#active-training-and-comparison-workflow) ·
[Archived decisions](../docs/history/pilot-studies.md).

Training smoke checks on seed ID 51 (451000000 onwards) used only
development days. These deliberately short runs test saving, loading and
scoring. All ten direct controllers failed both demo tasks, so the smoke
runs do not establish comparative flying quality. Demo seeds 361000000
and 361000001 are separate from validation, confirmation and test.

```bash
python experiments/pilots.py train --strategy autonomous --run check-autonomous --seeds 51 --algorithms ppo sac recurrent-ppo td3 sac-balanced --seconds 1024 --workers 6
python experiments/pilots.py train --strategy cockpit --run check-cockpit --seeds 51 --algorithms ppo sac recurrent-ppo td3 sac-balanced --seconds 1024 --workers 6
python experiments/pilots.py train --strategy residual --run check-residual --seeds 51 --algorithms ppo sac recurrent-ppo td3 sac-balanced sac-recovery sac-both ppo-manager --seconds 8192 --workers 6
python experiments/pilots.py compare --out check-paired --panel demo --runs check-autonomous check-cockpit check-residual --workers 7
python experiments/pilots.py compare --out check-replay --panel test --workers 10
python experiments/pilots.py compare --out cleancli --panel demo --workers 2
python experiments/eval_suite.py --agent cockpit --buckets boss width_100m --episodes 1 --jobs 2 --seed-base 363000000 --out experiments/results/integration/legacy
python experiments/eval_model.py --agent cockpit --level night:ordinary --eval-seed-base 363100000 --eval-episodes 2 --out experiments/results/integration/public
python -m pytest -q
ruff check .
```

The public comparison reproduced the same 96 individual flight records
for the two packaged references on the existing forecast test. Checked
fingerprints, atmosphere, outcome, reserve, time, height, course length,
circling, straight flight, path distance, energy error and bank travel.
Autonomous finished 27/48 (17 reserve, 21 floor exits, zero timeouts).
Cockpit finished 35/48 (25 reserve, 13 floor exits, zero timeouts).
On 24 shared finishes the cockpit checkpoint averaged +0.75 km/h and
+0.98 min circling. This is a reproduction of the selected seed on two
dates. The prior three-seed mean remains 31.7 finishes. The two ordinary
legacy trials finished, the boss trial finished and the 100 m stress
trial hit the floor. No change to the default or the historical GIFs.
231 tests passed and Ruff was clean.

## 2026-12-14 · Forecast-declared Florida benchmark

Branch `codex/realistic-flight-benchmark`. [Protocol](../docs/season/protocol.md),
[results](../docs/season/README.md) and [hashes](../docs/season/manifest.json).
Keep the two packaged pilot weights unchanged. Use a single Torch thread per worker.
The following are stage commands from the study checkout. Use the isolated wrapper
in the [experiment guide](README.md#seasonal-forecast-benchmark) to repeat them.

```bash
python experiments/season_weather.py
python experiments/season_train.py prepare
python experiments/season.py calibrate --workers 14
python experiments/season.py freeze
python experiments/season_train.py train --workers 20
python experiments/season_score.py probability options --workers 5
python experiments/season_fixed.py --workers 5
python experiments/season_train.py train --workers 2
python experiments/season_score.py validation confirm test challenge stress regression --workers 15
python experiments/season_report.py
python experiments/season_visual.py
python -m pytest -q --tb=short
ruff check .
```

Cached HRRR extracts use numcodecs 0.16.3 for download only. 162 of 180
dates met the timestamp check. The 2023-only training extract matched the
full inventory. A separate `season_repeat.py preview01 --preview` reproduced
the offer file byte for byte. The working Windows environment used
`PYTHONPATH` with the repo and experiments directory, and set
`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1.

Thermal calibration used 371000000 + 1000 × observed date index + 0…7,
384 simulated 30-minute windows including early exits. Policy training
used 381000000, 382000000 and 383000000 plus episode index, with each
recipe resetting the sequence. 131072 nominal simulator seconds each.
Direct PPO seed 383000000 ran out of memory during rollout allocation.
It was retrained from initialization in isolation with the same factory,
seed and budget. Its hash and source were verified before the two-worker
resume collected all 30 terminal records. The top-level training wall time
is for this collection pass. Per-run timings describe the successful jobs.
An earlier shell startup also failed during memory pressure and was retried.

The probability, validation, confirmation and test seeds use offsets
372000000, 373000000, 374000000 and 375000000 plus the zero-based index
in the sorted available calendar. Options, challenge and stress reuse test
cases deliberately. The exploratory fixed-distance control uses those
same indices even on declined days. Regression uses 376000000 + 10000 × sky
index + 100 × family index + 0…1. Paired 10000-draw bootstrap seed 377000000.
Separate test fixtures use 378000001–2. During training 1040 validation
and primary jobs were cached early using the same scorer and [partial
checkpoint lock](../docs/season/early.json). The original queued evaluation
stopped at the absent training manifest. The resumed evaluation used
the complete lock and remaining cases. Across nine panels there were
2684 scored flights, including 120 exploratory fixed-distance controls.

The day screen separated the fixed-distance results but the sizing rule
reduced both reference pilots' completed distance. The compact thermal fit
lost on the independent track checks. Direct SAC finished zero of 105
primary flights, direct PPO six. Balanced replay with recovery finished
61/105, yet its representative finished only 1/6 on confirmation. See the
[full gate table](../docs/season/gates.csv) for all ten training recipes.
Recurrent PPO passed the primary, confirmation and challenge checks,
but its 12 reserve finishes on 24 legacy tasks fell short of cockpit's
13. No promotion. All 244 tests passed and Ruff was clean.

## 2026-12-14 · Regional preflight and recurrent PPO

Branch `codex/forecast-recurrent-ppo`, parent `07169d2`.
[Protocol](../docs/horizon/protocol.md) · [Forecast and policy results](../docs/horizon/README.md)
· [Offline repeat](README.md#regional-preflight-and-recurrent-training).
Stage commands below used the project virtual environment with the project and
experiments directories on PYTHONPATH. OMP, MKL, OpenBLAS and Torch each used
one thread per worker. The archive step reused numcodecs 0.16.3 in the ignored
flight archive dependencies directory. Offline runs use the two packaged grids.

```bash
python experiments/horizon_train.py --workers 6
python experiments/horizon_archive.py
python experiments/horizon_score.py train --workers 7
python experiments/horizon_plan.py
python experiments/horizon_map.py
python experiments/horizon_repeat.py horizonPreview --preview
python experiments/horizon_score.py validation confirm test deterioration plans legacy --workers 12
python experiments/horizon_report.py
python experiments/horizon_visual.py
python -m pytest -q --tb=short
ruff check .
```

The 13 UTC planning and 16 UTC simulator forecast pairs covered all 108 dates.
The previous launch screen selected 42 of 60 new 2025 dates. Development used
35 accepted 2023 dates, validation seven 2024 dates and confirmation six.
The initial six-worker development invocation failed at reset because the
base environment aged its temporary field before the spatial pattern existed.
No flight row had been scored. Archived that first lock, delegated temporary
field initialization to the parent and restarted. Repeated-reset and common
sky tests now cover this path. The isolated preview flew one development case
and reproduced the schedule and standalone HTML byte for byte.

Standard and weakening recipes each trained with 381000000, 382000000,
383000000 plus episode index, retaining the prior training draw and adding
curriculum permutation stream 401 for the latter. The original 1× controls
are intermediate snapshots from the standard runs. Six final checkpoints
each have 1024 updates at 4×. Policy training uses only seasonal 2023 weather.
Regional geometry uses YYYYMMDD and stream 405. Physical seeds add MMDD to
411000000 for development, 412000000 for validation, 413000000 for confirmation
and 414000000 for all test variants. Legacy uses 415000000 + 10000 × sky
index + 100 × family index + 0…1. Bootstrap seed 416000000, 10000 paired
resamples. Test fixtures use 417000001–2.

1641 distinct audited episodes across seven panels include 140 planner
development flights and 350 additional route sizes. The three standard
1× seeds each finished 21/42 on the new fixed tasks. The 4× seeds finished
18, 15 and 18. Extra weakening exposure plus the reserve cost finished 18,
20 and 14. In the deterioration test these groups respectively finished
22, 17 and 18 of 126. Neither new policy qualifies for promotion.

The 60 km reference flights produced 22 autonomous and 19 cockpit
finishes, with 15 and 14 reserve finishes. The regional planner produced
18 and 14 finishes with 9 and 10 above reserve. It raised autonomous
distance from 1320 to 1480 km, left cockpit distance at 1140 km and failed
the predeclared planner checks. No packaged policy or default changed.
254 tests passed. Ruff was clean.

## Horizon v2, feasibility, strategic control and checkpoint selection

Branch `codex/horizon-v2-strategic-soaring` from `d6342c6`.
[Frozen rules](../docs/venture/protocol.md) · [Results](../docs/venture/README.md)
· [Offline repeat](README.md#horizon-v2-and-strategic-control)

```bash
python experiments/venture_train.py --workers 6
python experiments/venture_weather.py
python experiments/venture_plan.py
python experiments/venture_map.py
python experiments/venture_score.py baselines alternatives fading_refs --workers 6
python experiments/venture_repeat.py ventureDemo --preview
python experiments/venture_score.py validation confirm primary fading legacy --workers 12
python experiments/venture_report.py
python experiments/venture_visual.py
python -m pytest -q --tb=short --basetemp experiments/results/venture/tests01
ruff check .
```

Run with the project interpreter and one BLAS and Torch thread per worker.
Train both arms with 381000000, 382000000 and 383000000 plus episode
index and the existing 2023 seasonal draw. Use YYYYMMDD with stream 405
for task shape. Add MMDD to 421000000 for validation, 422000000 for
confirmation and 423000000 and 424000000 for the two draws per test date.
Use the same test seeds for fading and for changes of distance. Legacy
uses 425000000 + 10000 × sky index + 100 × family index + 0…1.
Use 426000000 for 10,000 paired date resamples and 427000001 for the
privileged test fixture. The preview reruns a baseline case for a smoke
test and earns no extra credit.

An initial weather extraction needed the forecast issue time passed
to the release check. The archive advertised downward shortwave flux
but the historical tiles were incomplete. Use approximate solar geometry
uniformly across all years. Reject the late 2025-03-13 cloud mask.
The offline preview reproduced the exact fitted model, declarations
and viewer. A test fixture initially omitted the panel sample tick.
Correcting its constructor made the six pre-scoring tests pass.

Across 60 test dates, v2 improved mean absolute index error from
0.09079 to 0.09048 and changed three declarations. Fixed, v1 and v2
gave autonomous 20.00, 17.67 and 18.00 completed km per offer. Cockpit
earned 17.50, 21.67 and 21.67. V2 lost eight autonomous and four cockpit
reserve finishes against fixed. Keep the fixed control.

The neutral strategic control test used 427000002. The eight panels
contained 1,698 distinct scored episodes. All 24 frozen checkpoints
ran on seven validation dates each. Both recipes selected 4×, so the
terminal recurrent alias in the score table reuses the same flights.
Primary recurrent finishes fell from 128 to 121 of 246. Strategic PPO
finished 138 of 246, with 97 above reserve. Its completion gain over
Autonomous was 7.3 points (95% date interval −2.4 to +17.5). Strategic
failed confirmation and legacy checks. Recurrent failed the primary and
legacy checks. Neither qualifies for promotion.

Unprivileged policies collectively completed 74 of 82 primary cases.
The privileged pilot finished 44, including six missed by both packages.
In fading lift one of 22 cases had a finish at 60 km, rising to 12
at 40 km. The main test included every training seed. The confirmation,
fading and legacy tests used 383000000 for both selected recipes and
382000000 for the 1× control. The offline replay includes both recurrent
controls and five-second samples from the scored flights.
264 tests passed and Ruff was clean. Repeated the full checks using
`experiments/results/venture/tests02` after adding the feasibility counts
for unprivileged pilots. No packaged model or default changed.

## Strategic transfer, predictive thermal selection and risk-aware planning

Branch `codex/strategic-transfer-thermal-risk` from `b420161`.
[Protocol](../docs/stride/protocol.md) · [Results](../docs/stride/README.md)
· [Offline repeat](README.md#strategic-transfer-and-preflight-risk)

```bash
python experiments/stride_train.py --workers 9
python experiments/stride_score.py ref_fit reference --workers 8
python experiments/stride_score.py new_fit candidates --workers 13
python experiments/stride_plan.py
python experiments/stride_score.py routes --workers 10
python experiments/stride_report.py
python experiments/stride_visual.py
python experiments/stride_repeat.py strideDemo --preview
python -m pytest -q --tb=short --basetemp experiments/results/stride/tests01
ruff check .
```

Use one BLAS and Torch thread per worker. The three original Strategic
PPO weights are verified against Venture. New PPO runs use the matched
381000000, 382000000 and 383000000 roots plus episode number. The
curriculum permutation uses stream 431 and new weather choices use 432.
Each recipe uses 524288 nominal seconds and 256 updates. All final
weights count, without test selection. Archive verification labels
remain outside policy inputs. Geometry uses date and stream 405.

Add MMDD to 433000000 for regional development, 434000000 for
confirmation and 435000000 and 436000000 for the two newer primary
draws. Fading uses the same seeds. Legacy uses 437000000 plus 10000
times sky index, 100 times task index and 0 or 1. Resample development
dates and forecast shocks with 438000000. Bootstrap 10000 date samples
with 439000000. Test fixtures use 440000001. Reuse the exact draw for
each change of route length. The isolated preview earns no score.

The primary baseline finishes were 36/82 Autonomous, 40/82 Cockpit
and 121/246 Strategic. Mixed training finished 124/246, gained three
legacy finishes over Strategic and lost one fading finish. Its interval
for the primary gain includes zero. Predictive cues finished 111/246
alone and 103/246 with mixing. None passed promotion. Retain the
previous controls and keep the new weights under ignored results.

4,066 distinct audited flights include 630 for development, 1,876
fixed-panel flights and 1,560 route alternatives. The six risk-aware
policies all improved completion over fixed. None of the three reference
pilots beat both controls on distance. Mixed with risk-aware planning
earned 22.56 km per offered date, versus 20.67 fixed and 19.67 v2.
Retain it for research only. The isolated replay reproduced the fitted
planner, options and declarations byte for byte.

After scoring, investigate Autonomous's dependence on its observations
on both primary draws, reusing all 82 task and weather pairs per condition.

```bash
python experiments/stride_probe.py --workers 12
python experiments/stride_vario.py --workers 12
python experiments/stride_report.py
python experiments/stride_visual.py
python -m pytest -q --tb=short --basetemp experiments/results/stride/tests02
ruff check .
```

The 492 follow-up flights yielded 40 finishes without clouds, 32 with
the current frame repeated, zero without both vario signals, 29 without
gross, 19 without netto and 34 with netto reconstructed from gross and
the nominal polar. The unchanged result was 36. The original 272 tests
and the expanded 273-test suite passed. Ruff was clean. The additional
probes did not change the experiment rules, packaged agents or defaults.

## 2026-12-14 · Direct PPO, instrument realism, network size and simulator sensitivity

Branch `codex/flight-instruments-ppo-scale` from 2c3602f. The
[pretraining protocol](../docs/altair/protocol.md) fixes the comparisons
and promotion criteria. Use the repository virtual environment, the
repository root and experiments on PYTHONPATH, and one Torch, OpenMP,
MKL and OpenBLAS thread per worker. Raw samples, weights, traces and
per-flight records stay in ignored `experiments/results/altair/`.

```bash
python experiments/altair_samples.py --workers 4
python experiments/altair_distill.py --device cuda
python experiments/altair_train.py --workers 7 --device cuda
python experiments/altair_score.py controls --workers 7
python experiments/altair_repeat.py altairDemo --preview
python experiments/altair_score.py direct stress --workers 14
python experiments/altair_report.py
python experiments/altair_visual.py
python -m pytest -q --tb=short --basetemp experiments/results/altair/tests01
ruff check .
```

Timing seed 450000001, action-equivalence seed 450000002 and CUDA
smoke/isolated preview seed 450000003. Training seeds 451000000,
452000000 and 453000000 for every treatment. The four lanes use
the training seed plus 4 × local episode index + lane. Use Stride
streams 431/432, seasonal streams 951/952 and instrument stream 4417.
Four demonstration blocks of 16,384 observations use 454000000 +
10000 × block index + episode. Both imitation and PPO use CUDA.
The final checkpoints alone enter evaluation. No validation selection.

Use the Stride schedule and task generator. Add MMDD to 434000000 for
confirmation and to 435000000 and 436000000 for primary and fading. Legacy
uses 437000000 + 10000 × sky index + 100 × family index + draw (0, 1).
Stress uses the first draw on the first accepted date per month and
adds streams 455 (parameters), 456 (instrument errors) and 457 with
the minute index (cloud masks). Use 458000000 for 10,000 paired date
bootstrap draws and 459000001–459000003 for unit tests.

Reuse 1,072 verified reference rows for the two packaged pilots and
two three-seed managers (381000000, 382000000, 383000000). Replay
435000206 for all eight as an independent check. The 528 additional
reference flights test sensitivity. Score the 21 new checkpoints on
134 standard and 66 perturbed scenarios apiece. Exclude duplicate
rechecks from the 5,800 scored rows.

Mixed PPO retained the highest primary completion at 124/246. Basic
finished 107, Polar 95, Instruments 99 and Integrated 112. The three
distilled widths finished 121, 115 and 110 in ascending size order.
Width 128 gained 5.3 percentage points over Autonomous with an interval
spanning zero. It took an extra 17.8 minutes circling on shared finishes.
All new candidates failed the primary, legacy and combined stress checks.
Keep the original pilots. [Results, examples and limits](../docs/altair/README.md).

After primary scoring, add a separate preflight comparison at the user's
request. Use Stride's archived estimates for both packaged pilots. Require
the existing lower thresholds for both and decline when no route qualifies.
Maximize the smaller expected completed distance. Keep the same dates,
seeds and early weather across policies. Use the 60 km control both on
the original 41 dates and the stricter 24 dates. Keep promotion unchanged.

```bash
python experiments/altair_preflight.py --workers 10
python experiments/altair_planning_report.py
python -m pytest -q --tb=short --basetemp experiments/results/altair/tests02
ruff check .
```

The [additional 754 flights](../docs/altair/planned.csv) cover the
13 changed distances × two weather draws × 29 checkpoints. This brings
the study to 6,554 distinct scored rows including archived references.
With forecast-sized declarations Cockpit achieved 33/48 with 21 above
reserve versus 27/48 with 18 for Autonomous. All eleven families lost
distance per offer against the 41-day panel. The original 281 tests and
expanded 283 tests passed. Ruff passed. The interactive replay rendered
locally. The preflight preview used for reproduction only tests a short
training run and reload. No full second retraining was attempted.

## 2026-12-14 · Checkpoint retention and integration

Kept Autonomous as default and Cockpit SAC (323000000) for cockpit
experiments. Archived the trained Strategic and Mixed PPO managers
(381000000, 382000000, 383000000) from the original studies. All six
hashes match both the training records and Altair's controls. No new
training, selection on test outcomes or changes to flight behavior.

```bash
uv run python experiments/verify_checkpoints.py
python -m pytest -q --tb=short --basetemp experiments/results/retainedTests
ruff check .
```

Ran the verifier with the repository virtual environment in an isolated
export of tracked files. All eight replays of 435000206 matched the
published reference checks. These are duplicate verification runs.
The suite passed 284 tests and Ruff passed.

## 2026-12-14 · Preflight and in-flight pilot selection

Branch `codex/forecast-and-inflight-selection` from 9a92205.
[Report and fixed rules](../docs/relay/README.md). Use the local virtual
environment, repository and experiments on PYTHONPATH, one thread per
worker. The training output folder must be fresh.

```bash
python experiments/relay_train.py
python experiments/relay_plan.py
python experiments/relay_score.py controls 10
python experiments/relay_score.py switches 12
python experiments/relay_report.py
python -m pytest -q --tb=short --basetemp experiments/results/relay/tests01
ruff check .
```

Preflight uses archived 433000000 + MMDD training draws. PPO uses
461000000, 462000000, 463000000 + episode with manager seeds 381000000,
382000000, 383000000 respectively. Use 464000000 + MMDD for confirmation,
465000000 and 466000000 + MMDD for normal, first draw for joint changes
with streams 455–457. Bootstrap 467000000. Unit test 468000001.

Six CPU runs used 783,248 simulated seconds. No preflight or in-flight
selector qualified. The randomized variant finished 89/144 with 65
reserve finishes, versus ordinary switching at 88/144 with 67. Neither
improved combined stress completion over Autonomous. No further tuning.
286 tests and Ruff passed.

## Training speed (15 December 2026)

We stayed on Stable-Baselines3. In single profiling runs, SBX and TorchRL gave no
clear gain at eight parallel PPO runs, because the simulator takes 41-79% of the time.
Three changes went into `run.py` and `full_pilot_train.py` instead: a compiled cloud
map, no per-step info deep copy, and PPO updates on the GPU (`--update-device`).

Simulated seconds per wall second on an i7-13700F and RTX 4070, using the
`full_pilot_train.py` network and settings. Each figure covers 32,768 steps per run
after a warm-up of at least 8,192. Old and new code alternated three times.

| Parallel runs | Before, median (range) | After, median (range) | Gain in each pair |
|---:|---:|---:|---|
| 1 | 1,032 (909-1,125) | 1,714 (1,512-2,619) | 1.7x, 1.5x, 2.5x |
| 8 | 5,032 (4,844-8,853) | 9,575 (7,460-10,454) | 1.9x, 1.5x, 1.2x |

The new code won every pair. The spread is large, so treat the size of the gain as
approximate. The cloud map is bit-identical on 12,250,000 compared values, and
`verify_checkpoints.py` reproduces all eight published replays. GPU updates round
differently, so a new run will not match an older CPU run weight for weight.
`altair_train.py` and `day_train.py` keep their own frozen training loops.

## Cloud map and launch height checks (15 December 2026)

`python experiments/cloud_map_ablation.py` flew the packaged pilots with the 7 x 7 cloud map intact and
set to zero. Both arms used the same 60 starts per level, seeds 471000000-471000059.
[Flights](../docs/roadmap-data/cloud-map.csv).

| Pilot | Level | With map | Map at zero |
|---|---|---:|---:|
| Autonomous | `test:boss` | 38/60 | 20/60 |
| Autonomous | `night:ordinary` | 50/60 | 36/60 |
| Cockpit | `test:boss` | 38/60 | 13/60 |
| Cockpit | `night:ordinary` | 49/60 | 32/60 |

Autonomous lost 41 finishes and gained 9. Cockpit lost 46 and gained 4. Both trained with the map, so
this measures reliance on it, not what a pilot trained without it could do. A first attempt was
discarded: reused worker processes kept the map at zero for the normal flights too.

We also reset `StudySky` for the 82 fixed 60 km regional cases (41 dates, seed bases 435000000 and
436000000). The glider began above the median thermal top in 20, and above every top in 13.

Printing the reward settings inside the training environments gave `energy_ld=20`, no cap and no wind for
the day, season, regional and legacy skies used by `day_train.py` and `altair_train.py`. The autonomous
pilot's training used 34, a cap of 0 and wind. The effect has not been measured.

## Reward rerun for Cockpit and Strategic (E1, 15 December 2026)

The day, season and regional studies trained with `energy_ld=20`, no cap and no wind by accident. This
test asks whether that held the pilots back. `python experiments/reward_rerun.py` retrained both pilots
from scratch with that reward (`glide20`) and the corrected one (`surplus34`: 34, cap 0, wind on). Both
used the same skies, seeds 472000000, 473000000, 474000000, 475000000 and 476000000, and the original
budget of 131,072 simulated seconds. Each of the 20 checkpoints flew the same 82 regional 60 km cases
(41 dates, deterministic). [Flights](../docs/roadmap-data/reward-rerun.csv).

| Pilot | Reward | Finished | Finished, never below 300 m | Finished by seed (of 82) |
|---|---|---:|---:|---|
| Cockpit | `glide20` | 188/410 | 117/410 | 37, 39, 35, 36, 41 |
| Cockpit | `surplus34` | 178/410 | 108/410 | 36, 34, 39, 39, 30 |
| Strategic | `glide20` | 197/410 | 119/410 | 45, 41, 35, 33, 43 |
| Strategic | `surplus34` | 182/410 | 116/410 | 38, 34, 31, 35, 44 |

Change from correcting the reward, in points, with a 95% interval that resamples dates and training seeds:

| Pilot | Finished | Finished with the reserve |
|---|---:|---:|
| Cockpit | -2.4 (-12.0 to +7.1) | -2.2 (-9.8 to +5.6) |
| Strategic | -3.7 (-11.2 to +4.1) | -0.7 (-7.8 to +6.1) |

Correcting the reward did not help either pilot, and every interval includes zero. At this small budget,
the accidental reward does not explain their results. The test does not say what either reward would do
with longer training, and these 2025 dates have been used many times before.

## World pilot: the honest-input rebuild (15 December 2026)

Roadmap steps 2 to 6 in one day, on one RTX 4070 and 24 CPU threads. [Results](../docs/world/README.md),
[model card](../models/world/README.md). Validation (`val`) means 2025 days in Florida, Georgia, Texas and Illinois. Scores are
finish / finish with the 300 m reserve / crash, in percent.

**Seeds.** Training: 1,000,000,000 + 50,000,000 × seed. Checkpoint choice: 920,000,000 (2,048 flights). Comparison table:
921,000,000 (4,096). Later checks: 922,000,000 to 927,000,000. Locked test: 700,000,000 to 740,000,000, one block per panel.

**Data.** 619 of 620 HRRR region-days, each with a 13 UTC forecast for the pilot and a 16 UTC run as the hidden weather. 10 large-eddy skies for
training and 4 for validation.

### Final pilots

`world_train.py --name world --seed N --decisions 80e6 --les 0.15`, then 8,192 validation flights from seed 924,000,000.

| Seed | Validation | Speed (km/h) | Locked 2026 test |
|---|---|---:|---|
| 1 | 78.3 / 72.8 / 0.5 | 78 | 73.5 / 68.4 / 0.5 |
| 2 | 78.2 / 73.1 / 0.4 | 76 | 72.9 / 67.7 / 0.4 |
| 3 | 77.7 / 71.2 / 0.4 | 80 | 73.8 / 68.0 / 0.6 |
| **4, chosen** | 78.7 / 73.0 / 0.3 | 78 | 74.0 / 68.8 / 0.2 |
| 5 | 77.0 / 71.7 / 0.5 | 78 | 73.1 / 68.0 / 0.4 |
| Conventional, 100 tuning trials (other validation seeds) | 64.8 / 58.3 / 1.1 | 73 | 61.5 / 55.8 / 1.0 |
| Conventional with lift map, 70 trials (other validation seeds) | 64.6 / 58.7 / 1.0 | 68 | 62.0 / 56.8 / 1.2 |
| Shown the true lift (`upper`, 40 million decisions) | see table below | | 79.1 / 74.9 / 0.3 |

`world_score.py freeze` recorded the hashes at 19:36, before `world_score.py run`. The four extra panels were flown twice by
two overlapping processes with the same seeds. No pilot was changed or chosen after the test opened.

### Comparison runs

One seed each, 24 million decisions (20 s used 12 million and 5 s used 48 million, for equal flying time). `ab-full` is the final recipe at
this length. The interval resamples days, not training seeds.

| Run | Change | Validation | Finish against `ab-full` |
|---|---|---|---:|
| `ab-full` | none | 77.8 / 72.3 / 0.4 | |
| `ab-nomap` | no lift map | 77.7 / 72.3 / 0.7 | 0.0 (-0.9 to +0.9) |
| `ab-noforecast` | no forecast or lift map | 76.9 / 70.9 / 0.6 | -0.9 (-2.0 to +0.1) |
| `ab-nonotes` | no notes of past climbs | 77.2 / 71.3 / 0.4 | -0.6 (-1.5 to +0.5) |
| `ab-oldreward` | first reward of this project, γ 0.998 | 75.7 / 68.6 / 0.7 | -2.1 (-3.5 to -0.6) |
| `ab-plaincritic` | critic without hidden state | 75.9 / 69.3 / 0.4 | -1.8 (-3.1 to -0.6) |
| `ab-aux` | also predicts hidden state | 75.8 / 70.1 / 0.4 | -2.0 (-3.2 to -0.8) |
| `ab-guided` | teacher that sees true lift | 78.0 / 72.0 / 0.5 | +0.2 (-0.9 to +1.2) |
| `ab-scratch` | no imitation first | 61.0 / 49.8 / 0.5 | -16.7 (-18.8 to -14.7) |
| `ab-20s` | decides every 20 s | 71.9 / 65.3 / 0.6 | -5.9 (-7.3 to -4.6) |
| `ab-5s` | decides every 5 s | 77.3 / 71.3 / 0.5 | -0.5 (-1.3 to +0.4) |
| `ab-sac` | SAC, about 0.5 hours | 59.5 / 52.5 / 1.5 | -18.3 (-20.8 to -15.8) |

### What did not work

- **Voting crew.** Five pilots averaged: +0.04 points (-0.8 to +0.9) over seed 4. Three pilots had looked 1.3 points better than seed 3.
- **Fine-tuning** seed 4 for 60 million more decisions at a lower learning rate: -0.3 (-1.1 to +0.5).
- **A network 3.3 times larger** with teacher guidance, 80 million decisions: +0.3 (-0.4 to +1.0).
- **SAC** fell from 58% to 12% finishes as the pull towards its imitation start faded. Three short tuning tries also dipped.
- **Recurrent network.** Stopped at 10 million decisions because it trained at 5,500 decisions a second, against about 25,000. Inconclusive.
- **First lift-map target,** the strongest point in each cell, could not be told apart between cells. Replaced with usable climb.
- **Ground heating as an anchor for thermals.** Large-eddy skies showed almost no link with moderate land contrasts, so it was cut from 0.25 to 0.05.
- **Landing fields.** Early pilots never chose to land, and about 8% of flights crashed. A rule in the shared autopilot fixed that, at a cost of up to a point of finishes.

### Mistakes to avoid repeating

- Numba kept compiled code after `air.py` changed, so several hours of early flights used the old sky. They were discarded. The cache is now keyed on all source files.
- A 1,024-flight input check suggested that hiding landing fields *helped* by 3.5 points (+1.7 to +5.4). On 6,144 new flights it cost
  0.4 (-0.4 to +1.3) for seed 4 and 1.0 (0.0 to +1.9) for seed 1. The published table uses 4,096 flights.

## 2026-12-15 · World training under wider conditions

Branch `codex/world-robustness`, starting at `7f37c64`.
[Report and flight replays](../docs/world/robustness/README.md) ·
[Decision rules](../docs/world/robustness/design.md) ·
[Locked inputs](../docs/world/robustness/freeze.json).
Fixed the first altitude reading and the time and drift used for delayed cloud images.
All entrants in the follow-up used those changes. We left the published 2026 results alone.

Run from the repository root using the existing CUDA environment, one Torch thread,
15 Numba training threads, 8 and 14 for concurrent validation workers, 4 for the
field audit and 20 for confirmation. The backfill workers below use the same
manifest checks as the main worker and skip completed scores.

```bash
python experiments/world_holdout.py
python experiments/world_transfer.py
python experiments/world_robustness.py sensors
python experiments/world_robustness.py validate --wait
python experiments/world_field_audit.py
python experiments/world_robustness.py validate --seeds 5
python experiments/world_robustness.py validate --seeds 3 --arms both guided wide
python experiments/world_transfer_report.py val
python experiments/world_robustness.py freeze --winner wide --sensor ground
python experiments/world_robustness.py confirm
python experiments/world_transfer_report.py confirm
python experiments/world_transfer_plot.py
```

- Continued frozen parents 1–5 using seeds 21–25. Each arm used the last update
  after 2,097,152 decisions, 15% LES, learning rate 0.0001 and entropy 0.002.
  Twenty runs total. Training used the original 2023–24 days. Guidance came
  from frozen `upper-1` with weight 0.08 decaying to zero by 60% of training.
- Paired 2025 validation seeds 950000000–950004095, normal and stress.
  Extra PPO alone changed stress finishes by −0.05 points, wider conditions
  by +0.73, teacher guidance by −2.37 and both by −0.11. The teacher-only
  students were faster on common finishes but lost reserves. No teacher arm
  advanced. A 1,550 m field margin lost 1.59 points of normal completion and
  missed the tolerance. Removing the guard increased stress field misses
  by 26.95 points. Also scored fixed −40/0/+40 m offsets, +40 m with the
  larger margin and an independent 8 m SD simulated ground reference.
- Paired confirmation seeds 960000000–960004095 on 63 eligible region-days
  from 64 new NOAA dates in 2022. Across five seeds the wider continuation
  gained 0.86 points of stress finishes (95% interval +0.11 to +1.60) and
  1.02 points of stress reserve finishes. Normal change +0.27 (−0.68 to +1.25).
  Promoted the preselected seed 4 continuation `transfer-wide-24-last.pt`
  as `models/world/wide.pt`. Keep original `pilot.pt` and lift weights.
  Ground calibration reduced misses but remains optional. Confirmation now spent.
- Scored 64 validation and 28 confirmation panels of 4,096 starts, plus 16,384
  field audit replays. Demonstrations used only seed 970000000 in validation
  weather at shift 1. Scored with `world_tools.fly` at 10 s and every 24 plans,
  then rendered with `world_media.py flight --seed 970000000 --split val --shift 1`,
  passing the appropriate `--pilot`, `--out`, `--scored` and optionally
  `--sensor ground`. [Demo manifest](../docs/world/robustness/demo/cases.json).

## 2026-12-16 · Lift, thermal decisions and transfer to new regions

The previous work and the user's controls reached GitHub main at `7eb9e2a`.
New branch `codex/world-lift-and-decisions`.
[Results and synchronized flights](../docs/world/frontier/README.md) ·
[Design](../docs/world/frontier/design.md) ·
[Reproduction](../docs/world/frontier/reproduction.md).

First ran `python experiments/world_transfer_control.py fly` and
`python experiments/world_transfer_control.py report` using the unmodified
previous simulator. Two panels were flown locally, and the remaining saved
panels became available during the run. The [control report](../docs/world/frontier/control.json)
reproduced the previous +1.19 point wider versus equal-budget stress comparison.

```bash
python experiments/world_frontier_weather.py
python experiments/world_frontier_map.py fit
python experiments/world_frontier_train.py
python experiments/world_frontier_flights.py val --group policies --wait
python experiments/world_frontier_flights.py val --group diag
python experiments/world_frontier_divergence.py
python experiments/world_frontier_replay.py
python experiments/world_frontier_rough.py
python experiments/world_frontier_report.py val
python experiments/world_frontier_flights.py freeze
python experiments/world_frontier_flights.py frontier --workers 2 --worker 0
python experiments/world_frontier_flights.py frontier --workers 2 --worker 1
python experiments/world_frontier_map.py confirm
python experiments/world_frontier_media.py modes
python experiments/world_frontier_media.py demo
python experiments/world_frontier_batch.py
python experiments/world_frontier_report.py frontier
python experiments/world_frontier_plot.py
python experiments/world_pilot.py --count 32
```

- RTX 4070, one Torch thread per process. Five map fits with seeds 81–85 on
  49,152 frames from seed 610000000, then 4,096 frames per check from seeds
  620000000 and 630000000. Maps improved probability calibration but the
  top-ranked cells had slightly less lift on both splits.
- PPO seeds 32–36 paired with five original wider pilots. Each of five arms
  ran 2,621,440 decisions with 2,048 aircraft, 64-step horizon, 20 updates,
  learning rate 0.00008, entropy 0.002, 15% LES and the wider training mixture.
  Extra PPO, probability and combined arms missed the normal speed gate.
  The thermal reward alone lost 0.62 stress finish points to extra PPO.
  No map ranked first among eligible arms.
- 105 validation panels on 980000000–980004095 and 40 confirmation panels
  on 990000000–990004095. Each used 4,096 common starts. The separate
  turbulence follow-up repeated ten validation panels after the first
  factor results. Raising roughness cost about 23 finish points in both
  settings. A ground reference reduced distance misses under drift but
  the new field continuation check exposed large differences in scoring.
- Locked 96 previously unused 2021 HRRR dates in six new states. The
  launch filter admitted 83 region-days. No map gained 2.00 stress finish
  points on average (+0.57 to +3.51), with gains in four of five seeds.
  It lost 0.90 km/h and circled 2.17 min longer on common normal finishes. Its difference
  from extra PPO on stress completion was uncertain. Promoted the designated
  `frontier-blind-35-last.pt` as `models/world/no-map.pt`, preserving
  `wide.pt` and `pilot.pt`. These dates are now used.
- The historical 726-pair decision audit failed to reproduce most trajectories
  under either current or archived sources and was excluded. The new mode
  audit matched both finalists in all 4,096 stress outcomes and durations
  at batch size 1,536. With 768, individual results changed. The seed 4
  advantage moved from +2.91 to +3.05 points. Independent demonstration
  seeds 975000000–975000127 included four potential gains that changed
  direction when scored alone. The published GIFs match separate individual
  scores for 975000048 and 975000001.

## 2026-12-16 · Review of the two World follow-ups

[Results](../docs/world/frontier/README.md#6-where-does-the-stress-gain-come-from) ·
[Intervals and hashes](../docs/world/frontier/followup.json).

```bash
python experiments/world_frontier_replay.py
python experiments/world_frontier_followup.py fly
python experiments/world_frontier_followup.py report
```

- The validation and confirmation tables of both studies rebuilt exactly from the saved flights.
- **Historical replay.** The first audit matched 253 of 726 pairs. The same script now matches all 726, as does a separate checkout of the
  old simulator. The cause of the first failure is unknown. `first-mode.csv` was replaced.
- **Follow-up flights,** seeds 990000000-990004095 on the opened 2021 days, 53 panels of 4,096. Stress with normal turbulence: no map minus parent
  -0.27 (-1.08 to +0.53), no map minus extra PPO -0.86 (-1.63 to -0.08). Large-eddy skies: -1.16 (-2.11 to -0.21) and -1.73 (-2.70 to -0.70).
  Normal with 2.5 times turbulence: +2.68 (+0.93 to +4.51) and +0.20 (-0.94 to +1.34).
- The no-map gain is a rough-air gain, so `wide.pt` is the default again and `no-map.pt` is the light version. This was decided after the
  confirmation was opened. The promotion rule and its result are unchanged in `frontier.json`.
- The conventional pilot finished 68.12% normal and 20.26% stress. The pilot shown the true lift finished 86.33% and 43.92%.
- The panels first ran from a scratch copy of the script. Re-flying three with the repository version gave identical files.
- **Effect of the earlier simulator fixes** (scan timing, first altitude reading) on three original pilots, seeds 921000000-921004095, one seed each,
  intervals by day: -0.88 (-2.16 to +0.47) for seed 4, +0.42 (-0.76 to +1.60) for seed 1 and -0.34 (-1.72 to +0.97) for seed 2.

## 2026-12-16 · Centring, lift information, other gliders, pace and memory

[Results](../docs/world/sensing/README.md) · [Design](../docs/world/sensing/design.md) · [All numbers](../docs/world/sensing/results.json).

```bash
python experiments/world_sense_centre.py tune --names <settings>
python experiments/world_sense_centre.py fit
python experiments/world_sense_centre.py map
python experiments/world_sense_study.py --arms <arms> --seeds 4 1 2 [3 5]
python experiments/world_sense_study.py --arms wide control learned both --seeds 4 1 2 3 5 --panels normal rough-normal calm-stress stress les rough16 --first 957000000
python experiments/world_sense_report.py write
python experiments/world_sense_sealed.py freeze
python experiments/world_sense_sealed.py fly
python experiments/world_sense_sealed.py report
python experiments/world_sense_context.py fly
python experiments/world_sense_context.py write
```

- 74 PPO runs from the five `wide` pilots (or the pilot shown the true lift, for `info-*`). 10,485,760 decisions each, 5,242,880 for `info-*`.
  Training streams start at 1,000,000,000 + 50,000,000 x (70 + seed). Screening flights 955000000-955004095 (centring settings) and 956000000-956004095 (trained pilots).
- **Passed:** learned centre +3.88 score points (+3.20 to +4.56, five seeds), better filter +1.17 (+0.53 to +1.82, five seeds).
- **Failed, three seeds each:** other gliders +0.13, speed bonus 12 / 20 / 32 +0.50 / -0.30 / -0.59 (none clearly faster), window 0.00, transformer +0.19, GRU +0.19,
  Transformer-XL -0.41.
- **Information only:** true lift within about 1 / 5 / 10 km +11.5 / +14.6 / +14.8, whole square +15.0, with ten minutes ahead +15.3, 5 / 10 / 20 minutes old +7.7 / +3.0 / -0.3.
- **Centring settings** (seed 4, not retrained, normal and 2.5 times turbulence): true centre +2.8 and +18.8. Fixed noise 0.05 to 4, delay 1.5 and 3 s, noise from errors or
  jumps, and their combinations changed normal finishes by -5.0 to +0.6 and rough ones by -4.4 to +3.9. The first learned centre (one point) gave +0.8 and +4.8 with the filter.
  The second (121 circles) gave +1.5 and +7.4 with a cost for moving.
- **Finalist** (957000000-957004095, five seeds): learned centre with the better filter minus learned centre alone -0.24 (-0.97 to +0.45). The simpler pilot went forward.
- **Sealed test** (17 December, 960000000-960004095, 2022 days in six new states, five seeds, locked in `af45e7a`): learned centre minus `wide` +6.93 (+6.27 to +7.58), minus control
  +4.49 (+3.85 to +5.10). Normal 77.5% against 75.0%, 1.29 km/h slower (-1.79 to -0.75). **Promoted** as `models/world/core.pt` with `core-finder.pt` (seed 4).
  The packaged pilot repeated 4,096 of the 957000000 flights exactly. The conventional pilot, flown afterwards on the same tasks, finished 58.4%.
- **Stopped run.** At 15:52 all workers ran out of memory while other work used the computer. Three part-trained pilots and one panel were restarted from the beginning. No result was lost or mixed.
- **Added during the study:** the `rough16` panel, the second learned centre and the combination rule. The notes in the design give the times.

## 2026-12-17 · Package updates and privacy cleanup

- Raised the minimum Python to 3.12 and updated Torch 2.6.0+cu124 to 2.16.0+cu132, Stable-Baselines3 2.9.0a2 to 2.9.2, filelock to 4.6.1 and every
  locked Pillow to 13.0.0. Numba 0.68.1 and NumPy 2.5.5 are unchanged. The old lock still covered Python 3.10, which the fixed Pillow does not support.
- Same 4,096 validation flights per cell (980000000-980004095, batches of 1,536, GPU) on the old and new packages. Finish change, with 95% limits by flight:

  | Pilot | Normal | Stress |
  |---|---:|---:|
  | `core` | -0.07 ± 0.58 | -0.42 ± 0.92 |
  | `wide` | -0.10 ± 0.64 | +0.07 ± 0.99 |
  | `no-map` | identical | identical |

  Single `core` and `wide` flights can end differently because of rounding in the lift map. To repeat an earlier study exactly, use its own commit and lockfile.
- A 3,145,728-decision training run from `wide.pt` took 128 to 131 s on both. It finished 74.0% on the old packages and 73.1% on the new (one seed, within noise).
- Republished `models/world/no-map.pt` without a folder path from the training computer. The network is unchanged
  ([digests](../docs/world/frontier/published.json)). `tests/test_public_files.py` now fails if a tracked file shows someone's home folder.
- Rewrote the Git history to remove the same folder path and a personal email address from old commits. The final files did not change. Every commit ID did:
  [old and new IDs](../docs/history/commit-ids.md).

## 2026-12-17 · Six thermal studies against Core

[Design](../docs/world/thermal/design.md) · [Commands and inputs](../docs/world/thermal/reproduction.md) ·
[Results, decisions and paired flights](../docs/world/thermal/README.md). Started at `8d3a326`. No changes
to shared physics, existing pilot weights or the default. One torch thread per worker.

- Used Core parents 4, 1, 2, 3 and 5. Training streams began at 5,000,000,000 + 10,000,000 × seed.
  Collected 120,000 geometry examples, including 35,370 from training large-eddy skies, and 67,200
  teaching states. Forked 33,600 climbs into six matched four-minute actions. Fitted geometry,
  departure and prediction networks for each seed. Used 500 + seed for departure training.
- PPO streams began at 6,000,000,000 + 10,000,000 × seed with torch seed 810 + seed.
  Five students and five controls each received 16 × 64 × 1,024 decisions with matched reward
  and optimizer settings. Other comparisons kept the Core policy frozen.
- Calibration used 128 Florida starts from 964,000,000 + 1,000,000 × seed for each of three gust
  settings. Five-second logs did not identify a better gust scale. The heading probe showed
  an east-only gust response in the variometer. Investigate on a separate physics branch.
- Ran `python experiments/world_thermal.py` with the arms and panels in the reproduction guide.
  Validation starts 961000000–961004095, independent illustrations 962000000–962000255,
  confirmation 963000000–963004095. Used three workers for sensitivity and four for confirmation.
  Ran `world_thermal_report.py` in order with `validation`, `freeze`, `verify`, `confirmation`,
  then `world_thermal_media.py examples` and `world_thermal_media.py plot`. One demo changed
  outcome at standalone batch size and was skipped. The published examples have standalone receipts.
- Rejected adaptive geometry (flat), early departure (lost reserve), predictions with PPO
  (−0.26 points vs equal-budget PPO), and the forecast planner (uncertain). Exact lift routes
  were diagnostic only. The 5 km, 20 s detector beat shorter range and slower updates on validation.
  Promoted `--pilot camera` as optional after +0.53 points (+0.10 to +0.98) across normal and
  1.6×, all five seeds positive. Verified the packaged profile with
  `python experiments/world_pilot.py --pilot camera --count 32 --device cpu`.
- All 160 batches contained 4,096 starts. Keep `data/world/thermal-2021.npz` and the
  [listed dates](../docs/world/thermal/weather.json) out of future independent tests.

## 2026-12-17 · Visual forecast and variometer

Started at `aa47cb8` on `codex/visual-forecast`. [Design](../docs/world/visual/design.md) ·
[Commands](../docs/world/visual/reproduction.md) · [Results and replays](../docs/world/visual/README.md).

- Fixed the gust projection in `flight.second` before scoring. Ran
  `python -m pytest -q tests/test_world_vario.py tests/test_world.py` (47 passed). Compared
  with 20 archived, hash-checked batches on 961000000–961004095. Core −0.50 points,
  fixed camera −0.59. Kept the physics correction. Rebuild the previous thermal study at `aa47cb8`.
- Used the five trained Core parents 4, 1, 2, 3, 5 with the shared centre finder. Ran
  `python experiments/world_visual_fit.py` on 8,000,000,000 + 10,000,000 × seed (sample RNG
  350 + seed, torch 1920 + seed). Trained five lift predictors and five optical-feature controls
  on 81,461 snapshots including 18,155 held out by training date.
- Ran `python experiments/world_visual_train.py` on 7,000,000,000 + 10,000,000 × seed
  (torch and NumPy 1810 + seed). Both PPO arms received 32 × 64 × 1,024 decisions per seed.
  Training used one torch thread per worker. A session interruption stopped training and scoring.
  Verified the 11 existing checkpoints and 21 completed batches and resumed missing jobs.
  Two scoring workers reached seed 5 before its weights existed. Repeated those jobs once ready.
- Ran `world_visual.py core camera predict direct control` in separate worker groups.
  Direct vision gained 0.14 points over matched PPO with an interval crossing zero and missed
  the speed and reserve limits against the fixed camera. The predictor won selection.
  Ran `world_visual_report.py validation`, `freeze`, `verify`, then `world_visual.py core predict
  --confirm --panels normal rough16 stress les` and `world_visual.py camera --confirm` using
  five workers. Scored 973000000–973004095 on 85 of 95 new site-days with 409,600 new flight
  evaluations across both splits. Exclude [these dates](../docs/world/visual/weather.json) and
  `data/world/visual-2020.npz` from future independent tests. Michigan 20200702 was unavailable.
- Ran `world_visual_report.py confirmation` and `world_visual_media.py` with `instrument`, `examples`
  and `compare`. The separate demo pool was 972000000–972000255. Three proposed cases changed
  in standalone inference. The two published comparisons have verified receipts for all pilots.
  The lift forecast cleared the locked rule against both references (+1.45 points vs Core,
  +0.68 vs fixed camera). Shipped the exact seed 4 predictor as optional `--pilot predict`.
  Verified it with `python experiments/world_pilot.py --pilot predict --device cpu --count 32`.

## 2026-12-18 · Camera reliability and learned route ranking

- Started at `991b84b` on `codex/cloud-reliability`. Wrote the [design](../docs/world/routes/design.md)
  first. Retained the corrected aircraft, guard and five paired Core and Predictive parents
  (4, 1, 2, 3, 5). See the [commands and methods](../docs/world/routes/reproduction.md).
- Ran `python experiments/world_routes_weather.py` and reserved 96 distinct 2019 dates.
  Exclude [these dates](../docs/world/routes/weather.json) and `data/world/routes-2019.npz`
  from future independent tests. The confirmation tasks sampled 70 of the dates.
- Ran `world_routes_train.py` with torch and NumPy seeds 2310 + parent seed and simulator
  starts 9,000,000,000 + 10,000,000 × seed. Used the final update of each run. The audit
  started at 10,000,000,000 + 10,000,000 × seed. Route PPO selected lower mean lift on
  all five optical settings across 19,585 eligible snapshots in training weather.
- Flew `world_routes.py predict` and `world_routes.py rank` on 961000000–961004095.
  Verified 20 prior normal and 1.6× batches. Added paired camera diagnostics during validation.
  Ran `world_routes_report.py validation`, `freeze`, `verify`, then `world_routes.py core predict
  rank --confirm` with five workers on 983000000–983004095 and `world_routes_report.py confirmation`.
  The 60 new validation and 75 confirmation batches total 552,960 flights.
- Ran `world_routes_media.py examples` on 982000000–982000255 and `world_routes_media.py comparison`.
  Eight proposed examples changed in standalone inference and were skipped. Verified six replays.
- [Decision](../docs/world/routes/README.md) · Retain Core and Predictive. Mixed errors cost
  Predictive 1.67 points and Route PPO 1.71 against their own standard views. Route PPO gained
  0.80 points over Core but only 0.06 over Predictive (−0.30 to +0.39, three seed wins).
  Keep the candidate weights and per-flight outputs under ignored `experiments/results/world/routes`.

## 2026-12-18 · Confidence, online calibration and downside planning

- Branched from `e915695` as `codex/trust-and-planning`. Recorded the [selection rule](../docs/world/trust/design.md)
  before training. The three independent additions share the same five frozen Core and
  Predictive parents (4, 1, 2, 3, 5). See [methods and commands](../docs/world/trust/reproduction.md).
- Ran `world_trust_weather.py` for 96 unused dates. Retire the entire [calendar](../docs/world/trust/weather.json)
  and `data/world/trust-2019.npz` from future confirmation. Independent flights drew from 79 dates.
- Ran `world_trust_collect.py` from simulator seed 11,000,000,000 + 10,000,000 × parent and
  NumPy seed 3020 + parent. Ran `world_trust_fit.py` with torch seed 4040 + parent.
  Used 247,819 snapshots including 54,278 held out by date. Kept the existing RL weights.
  Also smoke-tested the three options on training starts from 12,000,000,000.
- Ran `world_trust.py` on 961000000–961004095 and verified 30 archived controls. Ran
  `world_trust_report.py validation`, `freeze` and `verify` to lock Risk. Ran `world_trust.py --confirm`
  on 993000000–993004095 with five workers, then `world_trust_report.py confirmation`.
  The 60 validation and 115 independent batches total 716,800 new flights.
- Ran `world_trust_media.py examples` with 992000000–992000255 and `world_trust_media.py comparison`.
  Skipped 17 pairs whose contrast changed in standalone inference. Verified ten standalone flights.
- [Decision](../docs/world/trust/README.md) · Keep Core and Predictive. Risk lost 0.09 points
  against Predictive with two seed wins. Confidence gained 0.17 and Online lost 0.07.
  All three intervals against Predictive include zero. Keep research weights and raw
  flights under ignored `experiments/results/world/trust`.

## December 18–20, 2026 · Closed with Core

- [Decision and paired validation](../docs/world/december/README.md). Starting revision
  `7071c09`, parents 4, 1, 2, 3, 5, 4,096 development starts and two gust levels.
  Sampled Masked gained 0.525 completion points on the original schedule and 0.410
  with fresh launch groups. Neither 97.5% interval excluded zero. No independent
  weather was opened and no candidate was promoted.
- Retain Core seed 4 and the optional Predictive comparison. Keep the GPS correction
  from `d7fea06` and package the reset correction from `293b2c6`. Offline forecast
  modules and tests come from the local study history at `1f95314`. The five-minute
  forecast did not improve flight outcomes reliably. No runtime feed was added.
- Release checks use `python -m pytest -q tests` and `ruff check .`. Research stopped
  before confirmation. The study scheduler and raw working outputs stay outside the release.
