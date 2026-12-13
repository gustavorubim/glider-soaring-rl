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

## Speed with a ground-clearance reserve

**Question.** Can the agent finish the circuit sooner, spend less time circling and preserve
its ground margin? The baseline is the published capped agent on main at `b036790`, using the
original ASK-21 simulator. In this study the reserve target is 300 m AGL, 150 m above the
simulator's landout floor. Both policies can continue flying below the reserve until they
reach the floor. Terrain is flat. The reserve is an experimental target, not an operational
recommendation.

**Learned objectives.** Every run starts from the same capped weights. Train the incumbent
objective, a race clock, and the race clock with a reserve cost at two seeds (0 and 1).
The race clock charges 240 reward units times elapsed fraction of the task's deadline.
On a landout it also charges the remaining fraction. The undiscounted extra clock cost
therefore equals 240 for either kind of failure. A finish costs only its elapsed fraction.
The reserve term charges up to 0.20 reward units per second, proportional to the squared
fraction of the 150 m reserve deficit. Neither term taxes a banked turn just for taking lift.
The existing capped energy shaping, PPO discount and main simulator deadline handling
remain part of training. Each comparison uses the checkpoint saved at exactly 250k steps.

**Glide guidance.** The `final` mode hands control to a heading and speed controller only
on the last leg when a direct glide to the finish cylinder is affordable. It tests the
fastest commanded airspeed from 34, 32, 30, 28, 26 and 24 m/s. The estimate uses the level
polar, current position, heading, known waypoint, cylinder radius and sensed wind. It adds
250 m for the initial turn and 0.12 m/s sink, subtracts 1 m/s from predicted along-track
groundspeed and initially requires 150 m above the reserve in the predicted arrival.
While active it keeps an 80 m buffer. If no tested glide can
preserve the buffer, control returns to the learned pilot. The `cruise` variant also flies
directly at 30 m/s when above 1,250 m AGL, handing control back below 900 m AGL. The
policies receive no thermal coordinates. Guidance is inference-time control and can be
applied to unchanged PPO weights.

**Selection.** Use eight tasks from each of boss, dens_1, wind_2, width_250m, km_100 and
km_200, starting at 100000 + 1000 times the repository bucket index. Compare the incumbent,
its two guidance variants, both seeds of all three training objectives, and final guidance
on both reserve-trained seeds. Eligible candidates must preserve or increase both finishes
and finishes that stayed above reserve, with no increase in landouts, number of flights
dipping below reserve, or pooled fraction of time below reserve. They must also improve
mean deadline fraction scored across all tasks (charge each failure a full deadline), save
at least 1% mean paired elapsed time, and reduce mean circling minutes on common finishes.
Choose the largest mean percentage time saving among eligible candidates. If none passes,
the standalone final glide remains a fixed diagnostic. Independently, retain a pure PPO
variant and its same-seed equal-budget control on a smaller test panel.

**Measurements.** A circling run has at least 270° of continuous same-direction heading
change at 15° bank or more. All seconds of a qualifying run count, including sinking turns.
Straight on course means bank under 15° and ground track within 15° of the next waypoint.
Mean paired percentage saved is the mean of (baseline time − candidate time) / baseline
time on tasks both finish. Current and terminal altitude are sampled after each one-second
step. Floor crossings take precedence over finishes on the same step. Incumbent, final
guidance and the selection receive all 360 core and 150 stress tasks. Secondary policies
receive ten standard seeds per core condition.

```bash
out=experiments/results/speed_study
for seed in 0 1; do
    for arm in control clock reserve; do
        case "$arm" in
            control) set -- ;;
            clock) set -- --race-clock 240 ;;
            reserve) set -- --race-clock 240 --reserve-margin 150 --reserve-cost 0.20 ;;
        esac
        uv run python experiments/run.py --out "$out" --name "$arm" --seed "$seed" \
            --algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course \
            --energy-ld 34 --energy-wind --phi-cap 0 --level currhard \
            --init-model models/cloud_map_agent_cap/model.zip --lr 1e-5 --ent-coef 0 \
            --n-epochs 10 --n-steps 2048 --clip-range 0.2 --eval-level test:boss \
            --timesteps 250000 --eval-every 250000 --eval-episodes 1 \
            --eval-seed-base 25000 --save-evals "$@"
    done
done
uv run python experiments/speed_study.py --out "$out" --jobs 9
```

**Validation outcome and follow-up.** The final-glide rule and the incumbent each finished
37/48, landed out 11 times, and kept 36 finishes above reserve throughout. The rule saved
13.0% elapsed time and 8.7 minutes of circling on those 37 paired finishes. All 48 flights
had exactly the same below-reserve seconds with either policy. The aggregate numerator was
2,530 seconds, while total flight time fell from 542,869 to 486,704 seconds. Consequently
the below-reserve share rose from 0.47% to 0.52% and no candidate qualified under the
original rule. The fixed final-glide diagnostic went forward. The altitude-band cruise
rule saved 28.4% on its common finishes and finished 20/48 with 28 landouts.

The separately identified follow-up, `route`, extends the glide calculation across every
remaining waypoint. It budgets for each leg's projected headwind and crosswind using the
current sensed wind, a 250 m allowance per leg and 35 m height per intermediate turn.
It still hands control back to PPO whenever the remaining route fails the budget. It
was specified after validation and before evaluating its held-out outcomes. Run
`experiments/speed_study.py --out "$out" --jobs 4 --route-followup` to reproduce its
48 validation and 510 benchmark flights. The initial selection is kept as recorded.

For an additional check on simulator dependence, replay the incumbent and the two
glide rules on 30 fresh boss tasks at seeds 880000–880029 on this branch and on
the aircraft model from draft PR 14 at `ed8c29a`. Use `experiments/speed_eval.py
--model models/cloud_map_agent_cap/model.zip --config models/cloud_map_agent_cap/config.json
--bucket boss --first-seed 880000 --episodes 30 --mode <off|final|route> --out <csv>`.
Add `--sim-root <PR14-checkout>` for the independent simulator replay. These flights
use the same weights and starting conditions and are separate from selection.

A reserve sensitivity replay uses the same 30 fresh main-simulator seeds with a
500 m AGL target (`--reserve-margin 350`) for both the raw incumbent and the
whole-route guidance. It measures the effect of a different planning target.
The primary 300 m results and their original selection checks are retained.

### Held-out results on the Mac

| Policy | Core finishes / 360 | Core landouts | Core timeouts | Core finishes always ≥300 m | Stress finishes / 150 |
|---|---:|---:|---:|---:|---:|
| Published capped PPO | 213 | 136 | 11 | 192 | 17 |
| Same PPO with final-leg guidance | 220 | 136 | 4 | 198 | 17 |
| Same PPO with whole-route guidance | 222 | 136 | 2 | 200 | 17 |

On the 213 core courses the incumbent finished, whole-route guidance was quicker on
196 and tied on 17. It averaged 157.9 vs 183.7 minutes, a mean paired time saving of
16.4% (stratified paired bootstrap 95% interval 15.3–17.4%). Average task speed rose
from 34.2 to 41.6 km/h. Sustained circling fell from 53.1 to 45.7 minutes and the
straight-on-course share rose from 13.2% to 22.1%. The other nine finishes had been
timeouts. Final-leg guidance alone saved 12.0% and 6.5 minutes of circling. Across
220 common finishes whole-route guidance saved another 5.5 minutes over final-leg
guidance. On stress tasks all three finished 17/150, and the whole-route time saving
on those 17 was 4.4%.

All 510 main benchmark tasks had the same number of seconds below 300 m when replayed
with whole-route guidance and with the incumbent. On core flights that total was
39,469 seconds. The share of flight time below the threshold rose from 1.25% to
1.40% as total flying time fell. On shared core finishes, median arrival AGL fell
from 1,159 m to 550 m and median minimum AGL from 703 m to 540 m. Potential users
who want a larger reserve should set it explicitly. With the 300 m setting, the
number of core finishes staying above 500 m throughout was 165 for the incumbent
and 136 for the whole-route variant.

On the separate 30 fresh nominal tasks, whole-route guidance saved 10.2% with main
physics (24 finishes each) and 11.2% with the PR 14 aircraft (20 → 21 finishes).
When the planning and scoring target was raised to 500 m AGL on those same main
tasks, whole-route guidance saved 5.8%, retained all 24 finishes and landed with a
median 684 m, compared with 495 m at the 300 m setting. Both the incumbent and
the higher-reserve rule stayed above 500 m throughout 17 of those 24 finishes.

Forcing early cruise by altitude saved 32.5% on 40 shared successes in the 120-task
core panel, but finishes fell from 66 to 54 and landouts rose from 48 to 66.
The pure clock-plus-reserve PPO diagnostic (seed 1) finished 70/120 against 79/120
for its same-seed equal-budget PPO control. On their 59 shared finishes it averaged
1.2 minutes longer and 3.6 minutes more circling. Simply changing the reward did
not establish a speed gain in this two-seed, 250k-step comparison.

The four side-by-side GIFs show the median proportional saving among core common
finishes, the median incremental gain among multi-turnpoint successes where route
guidance saved at least a minute over final-leg guidance, the first nominal early-cruise
landout where the incumbent finished, and the median proportional validation saving.
Each trajectory was checked against the scored time and progress. The maps use a
shared scale and the altitude chart marks the 300 m reserve. The regular suite CLI
also reproduced the nominal route-policy flight on seed 39000. All 510 incumbent
outcomes and durations matched the independent same-Mac main replay archived with #14.

Runs used a one-thread CPU PPO policy on the Apple M4, Python 3.13.5, PyTorch 2.9.1
and SB3 2.7.1. All six trained policies were evaluated at the fixed 250k snapshot.
The recommended experiment reuses the published weights with opt-in `--speed-guidance route`.
[Complete scorecard](../docs/speed-reserve-data/scorecard.md) ·
[Per-flight data](../docs/speed-reserve-data) · [Flight GIFs](../docs/media/speed_reserve)

## Overnight generalization campaign, December 12–13, 2026

Active experiment on the branch stacked on #15. [Protocol and independent scoring](../docs/overnight-generalization.md).
The initial matched seeds are 710 and 711, initialized from the published capped agent.
Four 750k runs compare the original discount with exact discounted shaping at gamma
0.9995 on the corrected aircraft. Four more 750k runs compare a mixed weather and
instrument curriculum with and without causal lift memory. Each saves 125k milestones.
Two seeds each of low-launch recovery and route-guided training follow at 500k steps.
All failures and checkpoints remain in the local campaign ledger. Selection uses
audited physical flight outcomes. Canonical and fresh sealed test results are withheld
during search.

### First screening and validation snapshot

The capped reference finished 16/24 in screening and 38/80 on the separate ranking
panel. The #14 warm start finished 14/24 and 42/80. The mixed-weather model with
causal lift memory, training seed 711 at 125k, finished 46/80 with 34 landouts
and 41 finishes maintaining 300 m throughout. The references had 42 and 38 landouts
and 34 and 37 reserve-preserving finishes. Common successful flight time was 4.0%
longer against the capped policy and 0.3% shorter against the warm start. Against the
capped policy it gained 18 finishes and lost 10. At 375k the same seed finished 40/80.
These are selection data. The independent confirmation and sealed tasks were still
unopened when this snapshot was written.

The next wave starts from a qualified validation parent and includes two independent
training seeds per intervention. A separate training experiment captures complete
training flights with causal instrument-based alternatives and smooth action perturbations,
retains only matched successful rescues or faster, clearance-preserving finishes,
and fits actors to these demonstrations with an unchanged-policy anchor. A second
experiment compares plain PPO, randomly reflected cockpit presentation, and an
auxiliary reflection-consistency update. No uplift from either method is established yet.

[Training commands and run state](../docs/overnight-data/training.csv) ·
[Checkpoint evaluations](../docs/overnight-data/evaluations.csv) ·
[Protocol](../docs/overnight-generalization.md)

### Training directly against outcomes and checking the physical failure modes

Two additional seeded comparisons start from the 125k lift-memory checkpoint.
The terminal-only objective delivers zero until the independent scorer ends the
episode. Every failure returns −1. A completed circuit returns 1, plus at most
0.25 for time remaining and 0.25 for a full flight above reserve. The paired shaped
arm adds only differences of a bounded potential with zero terminal potential and
unit discount. Every episode checks that the full return plus the starting potential
equals its independently adjudicated terminal payoff. A matched long-horizon PPO
control retains the prior energy objective. All arms reset the critic to adapt to
the return scale. These are training alternatives. All are scored by the same
frozen physical evaluator and reference policies.

An instrument-contact diagnostic reproduced 64 previously scored flights (two fixed
policies, 32 tasks each). The capped reference landed out on 23 of the 32. In the
last ten minutes of those landouts, 15 had no sustained strong netto contact, seven
had contact without a captured climb, and one had a captured climb. The subsequent
training-only teacher compares bounded, reachable diversions toward a distinctive
observed cue with the parent pilot. It releases control on measured lift, approaching
the target, dwindling height or expiry, and avoids repeatedly chasing a failed target.
Only successful matched training flights meeting the same clearance and outcome
filters can contribute positive labels. The initial cue map is a coarse cockpit
input, and no true thermal coordinates are available to the teacher.

The mutable-checkout diagnostic initially rejected a ten-second replay discrepancy.
Controlled cache tests isolated a stale compiled flight step and the corrected public
source reproduced all 8,763 sampled rows for the discrepant case. Both 32-flight
diagnostics then matched the immutable source exactly. [Traces and checksums](../docs/overnight-data/numerical-parity.csv) ·
[Contact measurements](../docs/overnight-data/contact-diagnostics.csv) ·
[Neutral-reward and no-lift development checks](../docs/overnight-data/development-integrity.json)

### Lift memory, cruising efficiency and measured winds

Four matched 125k-step weather fine-tunes started from the capped pilot, with and
without eight causal instrument-history features. On the same 80 ranking flights,
plain/memory finishes were 42/42, 41/46, 35/42 and 40/45 for seeds 710–713.
Mean exposure below 300 m fell in all four pairs. The seed-710 model with memory
had three fewer reserve-preserving finishes. The same tasks recur across the four
training seeds. [Paired seed results](../docs/overnight-data/memory-ablation.csv)

Against the capped pilot, the seed-711 memory pilot completed eight more ranking
flights. On their 28 shared finishes it averaged 6.5 minutes longer elapsed,
5.0 minutes more circling, 8.9 km more distance flown and a 33 m lower minimum
altitude. Against the earlier warm start on 35 shared finishes, it averaged
1.1 minutes faster with 1.7 additional minutes circling. [Paired efficiency](../docs/overnight-data/development-flight-efficiency.json)

Measured-wind training starts from this seed-711 snapshot. Each of seeds 7601 and
7602 gets 500k steps under each of three weather settings. The synthetic setting
uses the existing mixed weather. Two settings substitute a Tampa Bay sounding
on half the starts, using either its measured vertical wind vectors or a log
profile matched to its 1 km vector. The study records both the 125k and 500k
checkpoints on common synthetic screening tasks, and the fixed 500k checkpoints
on all 29 July development dates under both wind models. Full commands and outcomes
are recorded in [the training ledger](../docs/overnight-data/training.csv).

On the first July date, both the capped and seed-711 pilots completed the 69.5 km
simulated course. The memory pilot took 84.4 minutes against 94.1, spent 9.5
minutes circling against 11.8 and reached a minimum of 538 m against 635 m.
The pilots shared the same measured wind, simulated lift and launch. The date
was chosen chronologically before either result was known. [Replay](../docs/media/overnight_general/first-july-sounding.gif) · [Episode records](../docs/overnight-data/first-july-sounding.csv)

### Contributions of the learned pilot and final-glide controller

With route guidance disabled on the same 80 ranking flights, the capped, warm and
seed-711 memory policies finish 38, 40 and 45 tasks. With guidance enabled they
finish 38, 42 and 46. The memory agent averages 15.6% less time and 7.6 fewer
minutes circling across the 45 flights it completes both ways. Ground exposure
and landout counts are unchanged for this comparison. The flight nearest the
median time ratio is seed 3309004, a 132 km course. The same weights finish in
279.6 minutes alone and 243.8 minutes with final-glide guidance. [Ablation](../docs/overnight-data/guidance-ablation.json) · [Paired replay](../docs/media/overnight_general/guidance-median.gif)

### Testing when to leave an established climb

The training pilot first flies each new course alone. At its first sustained turn
of at least 210°, with indicated lift and over 500 m above the landout floor, two
counterfactuals replay the same prefix. Each reuses the task seed, all actions
before that decision and an SHA-256 check over every prefix observation. One tracks
the next waypoint at a commanded 29 m/s for up to 50 seconds. The other extends
the current turn for up to 50 seconds. Both return control to the same learned pilot
for the remainder, and the independent scorer supplies the actual terminal outcome.
The environment reward is zeroed throughout data collection.

A lesson must finish the course with at least the parent's reserve status and no
extra seconds below reserve. If the parent also finishes, a lesson must save at
least 2% of its elapsed time. Only actions inside a successful intervention are
imitated. Ordinary parent actions elsewhere anchor the policy. Each seed with at
least five qualifying decisions also gets matched 250k-step PPO fine-tunes starting
from the student and from the unchanged parent. Collection uses 96 new training
courses per seed, 7701 and 7702. Each configuration uses the same 24-task screening
block with seed shift 45000000. The parent is `weather_memory.s711.k125000`.

```bash
python experiments/overnight/thermal_choice.py --model "$PARENT_MODEL" \
  --config "$PARENT_CONFIG" --out "$RUN/thermal-decisions/seed7701" --seed 7701 --tasks 96
```

### Wave three, safety tradeoffs and scripted controls

The 500k-step slow-discount pilot (seed 1030) completed 48/80 with 32 landouts.
Its time ratio on 30 finishes shared with the capped pilot was 0.983, but its
mean time below 300 m per launch rose from 132.7 to 148.8 seconds. On its
successful flights, 37/48 stayed above reserve throughout. The lower-exposure
seed-5310 control finished 46/80, kept 43 above reserve, and averaged 105.9 low
seconds per launch. Its 1.05037 shared-finish time ratio narrowly missed the
1.05 gate. Both have a failed gate against the capped reference. The earlier
46/80 seed-711 memory pilot still clears both reference gates on ranking.
[Paired results and uncertainty](../docs/overnight-data/wave-three-comparison.json)

The scripted pilot with its usual climb rule finished 30/80, with 27 finishes
above reserve. Disabling only deliberate climbing turns produced 0/80 finishes
and 80 landouts, averaging 37.3% of the course completed. Both versions used
the same final-glide controller, instruments, wind and thermal fields as the
learned pilots. On the 21 courses the thermalling script and capped PPO both
finished, the script averaged 49.1 more minutes circling.
[All scripted flights](../docs/overnight-data/scripted-controls.csv)

At the fixed 500k training budget, the two seeds training on audited terminal
payoffs finished 17 and 15 of 24 screening tasks, against 15 and 14 for the
matched energy-reward controls. The telescoping potential variants finished
14 and 15. The parent finished 16. The potential variant reached 18 at 125k
for seed 7301 before falling to 14. [Every checkpoint and control](../docs/overnight-data/mission-objectives.csv)

Two follow-ups start from the fast, low-clearance checkpoint. One measures a
blend of the two wave-three pilots on 72 new training flights per seed, 7801
and 7802. The fast policy controls the glider above 850 m of indicated clearance
over the floor. The low-exposure policy takes over below 450 m, with a continuous
blend between. Its fixed-teacher performance is assessed before distillation.
Only a blend meeting the training-only completion, landout, reserve and clock
criteria is distilled and fine-tuned against an equal-budget fast-parent control.

The other follow-up compares terminal clearance weights 0, 0.35 and 0.70, with
two seeds (7901, 7902), 500k training steps and matched learning settings.
Only a completed course can incur this terminal clearance adjustment. It scales
with seconds below 300 m, up to 180 seconds. Every failure scores −1 and every
finish scores at least 0.25 even at the allowed maximum weight of 0.75. Terminal
potential is zero and the environment checks the full payoff identity every flight.

### Freeze the faster alternative before opening either primary test

The seed-711 capped continuation at 375k finished 45/80 ranking courses with
35 landouts, 38 finishes staying above reserve and 130.6 low seconds per launch.
On its 32 shared finishes with the capped reference, it took 4.2% less time and
circled 5.9 fewer minutes. On 33 shared finishes with the warm start it took
5.5% less time and circled 9.8 fewer minutes. Two new training seeds, 18111 and
18112, repeat the original command. The speed checkpoint was frozen with its hash
before any final test score. All six panels, matched reference comparisons and
independent physical checks run after the general candidate is also fixed.
[Predeclared comparison](../docs/overnight-data/speed-nomination.json)

### Wave four and the first matched thermal decisions

The log-wind control at 125k steps (seed 7601) finished 51/80 on ranking, with
29 landouts, 46 reserve-preserving finishes and 106.2 low seconds per launch.
It had 18 candidate-only and five reference-only finishes against the capped PPO.
On 33 shared finishes it took 4.8% longer and circled 8.6 minutes more. Against
the warm start it gained 11 and lost two, and took 1.3% longer on 40 shared
finishes. Its wind at 1 km came from actual training soundings, but its vertical
profile was a log curve. All three wind treatments, both seeds and both planned
checkpoints will be compared on the same 80 ranking cases and 29 July dates.
This expanded comparison follows the ranking result and is exploratory.
[Scores by condition](../docs/media/overnight_general/wave-four-rank.png)

On the same 132 km course previously illustrated for the guidance ablation, the
fixed speed alternative took 213.2 minutes, and the new completion candidate took
245.2. Both remained above reserve. [Paired flight](../docs/media/overnight_general/speed-and-wind.gif)

On 96 training courses for seed 7701, 81 reached the predefined thermal decision.
The unchanged pilot finished 61/81. Forcing an early departure finished 55/81,
and extending the existing turn finished 60/81. On individual matched courses,
22 departures and 19 extensions produced a qualifying safer or quicker finish;
the selected examples included five rescues in each direction. The subsequent
student trains only on the intervention actions. [Complete training comparison](../docs/overnight-data/first-thermal-choice-training.json)

Removing only cloud cues from all frames of the unassisted seed-711 actor cut
finishes from 45 to 28 and reserve-preserving finishes from 40 to 22; low seconds
per launch rose from 115.3 to 195.6. There were 25 intact-only and eight cloudless-only
finishes. On the 20 it completed both ways, it took 23.7% less time and circled
22.8 fewer minutes without the cloud cues. Cloudless-mix training therefore
proceeded under the previously recorded rule. [Matched results](../docs/overnight-data/first-cloudless-comparison.json)

### Cruise-speed experiments

Two training seeds (8201, 8202) test pitch-only teachers starting from the 51/80
log-wind checkpoint. Both leave the learned bank command intact. Their interventions
apply only in established wings-level cruise aligned with the next waypoint,
with at least 400 m of indicated clearance above the floor, and stop for a turn
or strong measured lift. The range teacher uses the nominal sink polar and the
estimated along- and crosswind. The speed-to-fly teacher also uses filtered
indicated vertical air motion and an estimate of the next climb derived from recent
turning climbs. At each feasible speed it compares predicted forward ground speed
with the sum of effective sink and expected climb. At lower clearance or long after
the last climb the estimate becomes more conservative. The FAA describes these
inputs to speed-to-fly decisions. [Glider Flying Handbook, chapter 7](https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/glider_handbook/faa-h-8083-13a.pdf#page=132)

Each seed uses 72 new matched training courses, with all parent, range and
speed-to-fly outcomes recorded. Only improved finishes meeting the clearance
checks supply teacher actions for a student. The student and original parent
then receive 250k matched PPO steps. Final scoring uses the same route guidance
as for all other learned pilots. [Auxiliary training commands](../docs/overnight-data/auxiliary-training-commands.csv)

### Negative controls and changes in failure mode

With intact inputs the unassisted memory pilot finished 45/80. Removing its
eight derived memory channels alone yielded 43 finishes. Removing its wind
estimate yielded 46 finishes, 24 landouts and ten timeouts, and increased
mean relative elapsed time by 6.4% on the 33 common finishes. Removing both
variometer channels together with the derived lift memory produced 80 landouts.
Altitude history remained available. Wind and lift effects therefore differ
even when the same learned weights and physical seeds are used. [All paired
interventions](../docs/overnight-data/instrument-availability.json)

The first clearance-blending teacher also failed its training-only budget gate.
The fast, lower-exposure and blended policies finished 41, 40 and 41 of the same
72 new courses at seed 7801. Of these, 40, 38 and 36 respectively stayed above
reserve. The blend averaged 126.3 low seconds per launch against 117.4 for the
fast parent. No blended student was fitted for this seed. The specified parent
control and independent second training seed still run.

### Retaining earlier skills during harder training

The actor-anchoring study starts from the 51/80 log-wind checkpoint, with seeds
8301 and 8302 on the difficult mixed-sky distribution. After each block of PPO
optimizer updates it restores 0%, 3.5% or 10% of the distance in actor parameters
toward their starting values. The critic remains free to adapt. The loss and task
reward are shared by all three arms. Each receives 500k steps; fixed endpoints
are compared over 48 development tasks. The study also records the action drift
and policy KL divergence on the same 4,096 observations sampled from previously
saved training flights. The full-anchor regression check restores the exact actor
even after the final update while allowing the critic to learn.

### Policy gradients from complete flight outcomes

A separate study delivers zero step rewards and trains from the independent
terminal payoff alone. Three stochastic copies of one policy attempt each
training scenario with identical physical conditions. Each flight's payoff is
compared with the other two on the same task. All-failure groups contribute
zero advantage. The training log retains their flights. A uniform reservoir
of actions per flight, weighted to reflect its full length, is used in a clipped
actor update. The Gaussian exploration scale stays fixed. There is no value
bootstrap at a rollout boundary.

Seeds 8401 and 8402 start from the same 51/80 checkpoint. Each planned seed uses
four updates of eight matched tasks with three flights per task. The PPO control
gets the same terminal payoff, initial policy and training domain. Its budget
rounds upward to the next complete 8,192-step PPO rollout. The groups and ordinary
PPO draw their training tasks differently. Both direct learners are evaluated on
the same 48 new development tasks, and then receive matched 250k-step conventional
PPO continuations when the full-flight method has a nonzero update. A two-flight
smoke group in which both pilots landed out produced exactly zero optimizer steps.

### Successful flights can still spend a long time low

The capped, warm, frozen speed and log-wind pilots dipped below 300 m on 46,
43, 42 and 34 of the 80 ranking starts. Among completed flights, the counts
were 4/38, 5/42, 7/45 and 5/51. Two finishes for each new candidate included
more than five minutes below reserve. None of the capped pilot's finishes did.
On the 33 courses that both the log-wind and capped pilots finished, the log-wind
pilot introduced three reserve breaches, recovered one and accumulated an average
of 40.1 additional low seconds. Of its 18 additional finishes, 17 stayed above
reserve. These counts distinguish genuine rescues from deterioration on courses
the reference already completed. [All clearance comparisons](../docs/overnight-data/ranking-clearance.json)

Independent telemetry replays matched every below-reserve finish for all four
pilots. On seed 3300007, a 134 km boss course, the log-wind pilot spent **974
consecutive seconds** below 300 m and reached 171 m. The capped pilot finished
with five seconds below reserve and a minimum of 296 m. The speed alternative's
longest uninterrupted low spell on a ranking finish was 704 seconds. [Paired
replay](../docs/media/overnight_general/reserve-breach.gif) · [Every low spell](../docs/overnight-data/ranking-low-spells.json)

Training seeds 8601 and 8602 therefore compare three terminal objectives from the
log-wind parent. They use zero additional clearance cost, the earlier capped cost,
or a bounded cost combining duration and depth. The last costs 0.70 times the
sum of 65% × `seconds / (seconds + 180)` and 35% × the maximum fraction of the
150 m reserve buffer consumed. Longer and deeper low flights continue to receive
a higher cost. All genuine finishes still outrank all failures. Each arm receives
500k steps, with matched validation on 48 new tasks. These tasks exclude the
illustrated ranking case and all final-test seeds.

### Behaviour measured from recorded sailplane tracks

All 240 development replays of the capped, frozen speed and log-wind pilots
reproduced the independently scored episodes. The field study processed 187 public
competition logs, of which 157 passed the duration, span and coverage checks. Only
11 logged at one-second intervals for at least 90% of valid in-window recording
time, across five days. At this cadence median circling time was 42.6% in the
field cohort and 54.1%, 54.8% and 56.8% for eligible flights of the three simulated
pilots. Recorded rising circles gained 1.33 m/s, against 0.63, 0.61 and 0.64 m/s
in simulation. Aircraft, weather and terrain differed. Thinning 61 denser field
records to roughly eight-second fixes reduced measured circling share by a median
of 12.7 percentage points. A second set of independently verified replays tests
the cadence effect on the simulated paths. [Field comparison, sources, sample
counts and sensitivity checks](../docs/overnight-data/flight-behaviour.md)

### The fifth wave gains completions at a time cost

The cue-diversion student at seed 2602 and 250k PPO steps finished **53/80**,
with 23 landouts and four timeouts. Of the 53 finishes, 51 stayed above reserve.
Mean low exposure was 95.1 seconds per launch. On the 33 shared finishes with
the capped pilot, it took 16.4% longer and circled for 13.8 additional minutes
on average. Against the warm start it took 12.2% longer on 35 shared finishes.
It missed the time gate against both. One of its two below-reserve finishes
accumulated 1,084 low seconds on seed 3300007. A fixed-budget ranking comparison
includes both diversion training seeds and both matched PPO controls before
attributing the gain to the demonstrations.

Seeds 8701 and 8702 test whether the 53-finish parent can learn faster flights
without buying speed by going low. Every physical failure receives −1. In the
baseline, every finish receives a clock bonus of 0.25 times unused time fraction.
Two alternatives pay the bonus only for a completely reserve-preserving finish,
with weights 0.25 and 1.0. All three preserve a separate 0.25 reserve bonus
and the same bounded potential with unit discount. Each arm uses 375k PPO steps
and the same starting actor, optimizer settings and 48-task discovery comparison.

The altitude-sensitivity study independently replays the capped, speed and
51-finish pilots on all 80 ranking starts at indicated offsets of −25, 0 and
+25 m. The glider, winds, thermals, true altitude and endpoint scorer are fixed.
Both the egocentric actor and the common glide controller see the indicated
altitude. All zero-offset outcomes must exactly reproduce the canonical ranking
before interpreting the offset runs. These are simulated instrument interventions.

### Repeating the frozen speed recipe

Both additional training seeds matched the original source, parent weights and
training settings. At the predeclared 375k checkpoint, seed 18111 finished 45/80
with 42 reserve-preserving finishes, and seed 18112 finished 37/80 with 33.
Relative elapsed times on shared finishes against capped PPO were 1.032 and
0.993. On the same panel the two original training seeds, 710 and 711, finished
41 and 45, with time ratios of 1.107 and 0.958. Only the originally nominated
seed 711 improved both completion and common-finish time over both references.
All four use the same ranking courses. The final evaluation still tests the
precommitted weights. [Complete seed-level comparisons](../docs/overnight-data/speed-repetition-ranking.json)

An offline turning diagnostic also replays the first four ranking seeds in the
ordinary, sparse, wind and combined changing-sky families. For each complete
banked revolution, it samples the same flown turn shape at its actual location
and with its centre translated to as many as three nearby active core locations
within 600 m. Both calculations use the same frozen weather and altitude.
The aircraft cannot perform such a translation in flight. This is an analysis
of available lift in the simulator. The policy and its training reward receive
none of the core locations or translated lift measurements, and the instrumented
flights must reproduce their scored endpoints.

All 64 diagnostic flights matched. For the 51-finish policy, 82 of 775 scored
revolutions gained less than 0.4 m/s of energy height on average. Only five of
those 82 gained at least 0.5 m/s of sampled lift when the same turn shape was
translated to a nearby core. For the 53-finish pilot the corresponding count
was 27 of 112 weak turns in 679 scored turns. This diagnostic holds turn shape,
altitude and field strength fixed. It measures a local opportunity and cannot
determine the optimal route or bank angle. [Per-flight results](../docs/overnight-data/orbit-opportunities.json)

An independent training trial tests departures after one or two whole weak
revolutions using indicated altitude, airspeed and yaw. The rule requires
clearance above the landout floor greater than 650 m, a visible onward cloud cue
inside a conservative glide budget, and a weak measured climb. It can intervene
for up to 35 seconds, at most three times per flight. The rule receives no true
thermal positions. Seeds 8801 and 8802 each supply 64 matched training courses
for the unassisted 53-finish parent and both alternatives. A student is fitted
only if a fixed teacher improves time and circling on shared finishes and
preserves completion, reserve and all-start time cost over its whole cohort.

### Transfer to different wind profiles

All nine policies were evaluated on all 29 paired July courses. Their wind at 1 km, course
seed and twin fingerprint matched on each date. At the preplanned 500k checkpoint,
training on full measured wind profiles finished 9/29 on July's measured profiles
for each training seed; synthetic-weather controls finished 9 and 8. Training
on log winds matched to the recorded 1 km vector finished 10 and 12. The same
log-trained models finished 12 and 11 on the July log-profile twins. The larger
ranking result at 125k and the 500k July comparison answer different questions.
[All arms and paired dates](../docs/overnight-data/july-wind.md)

Across the 28 policies with complete ranking results after wave five, at least
one pilot finished 73/80 courses, and at least one finished 72/80 above reserve
throughout. The highest individual finish count was 53. Five of the seven
courses without an observed finish were in the combined-stress family and two
in the sparse family. These are lower bounds on the number of solvable tasks.
Pooling different policies' results does not produce a deployable 73-finish
pilot. The final report computes the same overlap for the precommitted pilots
on matched sealed flights. [Ranking witnesses and missed opportunities](../docs/overnight-data/ranking-witnesses.json)

### Paired intervention results

At 250k PPO steps, both cue-diversion students gained finishes against their
same-seed controls: 46 versus 44 for seed 2601, and 53 versus 45 for seed 2602.
The corresponding reserve-preserving finishes were 45 versus 42 and 51 versus
41. Both students took longer on their shared finishes, by 1.8% and 11.0%.
These 80 ranking cases were used in development. [Fixed-budget paired results](../docs/overnight-data/diversion-fixed-validation.json)

Training-family sampling did not produce a consistent winner. On 24 matched
discovery flights at 750k, sampling families in proportion to past failures
finished 18 and 13 for seeds 7501 and 7502, against 14 and 15 for uniform sampling.
The learning-frontier arms finished 13 for each seed. At 125k the frontier and
uniform policies for seed 7502 had byte-identical learned parameters. The early
comparison for this seed supplies no evidence of different flight behaviour.
[All checkpoints and training family counts](../docs/overnight-data/group-curriculum-development.json)

### No-lift controls with measured wind shear

The four development pilots and a controller alternating opposing pitch commands
every 15 seconds each flew 29 thermal-free courses with measured July horizontal
wind profiles. Vertical gusts were disabled. All 145 flights landed out. The
largest net horizontal-wind contribution was 15.8 m of energy height, while mean
drag losses ranged from 867 to 890 m across pilots. The wind-shear and drag accounting
closed to within 0.000001 m on every step. Another 32 changing-sky development
flights reproduced their original scored endpoints while separating thermal lift,
vertical gusts, wind shear and drag. The final two nominated policies and capped
reference undergo the same check after lock. [Physical ledger and individual flights](../docs/overnight-data/development-wind-energy.md)

The reserve-qualified deadline cost charges a full deadline for a failure or
for a completed flight that dipped below 300 m. A reserve-preserving finish costs
its elapsed fraction of the task deadline. On ranking, these averages were 0.820
for capped PPO, 0.818 for the warm start, 0.784 for the frozen speed pilot, 0.762
for the 51-finish pilot and 0.778 for the 53-finish pilot. The final comparison
reports it alongside actual outcomes, shared finish times and prolonged low spells.
The original selection gates remain the ones used to nominate the candidates.
[Both deadline measures](../docs/overnight-data/validation-deadline-cost.csv)

### Indicated-altitude robustness and equivalent clearance feedback

On unchanged physical ranking starts, a −25 m altimeter offset reduced the
51-finish pilot to 39 completions and 31 reserve-preserving finishes, with 186
seconds low per launch. At +25 m it finished 47 and preserved reserve on 40.
The capped reference finished 34, 38 and 41 at −25, zero and +25 m, while the
speed candidate finished 42, 45 and 46. All 240 zero-offset replays matched
their canonical outcomes and timings. [All nine settings](../docs/overnight-data/altimeter-sensitivity.md)

Seeds 9001 and 9002 compare ordinary training with an independent ±25 m uniform
altimeter error per flight. The true sky, aircraft dynamics, terminal outcomes
and reserve measurements stay physically matched for the same controls. Both
arms start from the 51-finish checkpoint, train 375k steps, and are tested on
48 new courses at each of the three fixed instrument offsets.

Seeds 8901 and 8902 use the same terminal objective from the 53-finish parent.
Time savings count on true reserve-preserving finishes, and completed low flights
incur the bounded duration/depth cost. The treatment additionally supplies the
change in a running negative exposure potential. Its terminal potential is zero,
so under unit discount the full-flight return matches the control for identical
trajectories. The environment checks this identity every episode, including
failures. A regression test exercises a low flight and shows the two arms have
different step feedback and the same total payoff. Each receives 375k steps.

The full 12-checkpoint wind matrix is also available. The 51/80 log-wind checkpoint
at seed 7601 finished 7/29 measured July tasks. At the same 125k point, seed
7602 of the log-wind arm finished 39/80 ranking tasks and 11/29 measured July
tasks. The same-seed synthetic controls finished 43/80 and 45/80 on ranking,
and 7/29 and 11/29 on July. This weakens a claim that the 51/80 result establishes
a general benefit from changing the wind-training distribution.
[Every treatment, training seed and checkpoint](../docs/overnight-data/july-wind.md)

In the clean-install follow-up, the original applied controls reproduced all
four discrepant flight endpoints under the fresh runtime, with less than a
micrometre of position difference at any replayed step. The new runtime predicted
identical clipped commands on all 50,800 saved original observations tested.
A second clean virtual environment pinned to the recorded library versions
reproduced all 80 endpoint measurements and the three model-card demonstration
rows. [Pinned replay instructions and evidence](../docs/overnight-data/runtime-replay.md)

The sealed score reader checks the immutable source commit and scientific
working tree, the recorded model and configuration, the actual command's
controller, its exact condition and seed slice, and the completion count in
the execution receipt. A real July evaluation chunk passed this verification
before lock. The six sealed panel source paths were also checked before any
final scores were opened.

### Pressure to finish and deployment reproducibility

All four ranking timeouts of the 53-finish pilot ended aloft at 1,249–1,673 m,
with 28.7–55.6 km still to fly. Seeds 9101 and 9102 test genuinely shorter training
deadlines against the same parent and objective. The control keeps the ordinary
budget. Half of the treatment flights keep it, and the rest draw a fraction
between 0.70 and 1.00 from a separate random stream. The cockpit clock shows the
budget at launch. The environment adjudicates expiry as terminal failure. The
two arms are scored on 48 matched new tasks at both 100% and 80% of the usual
deadline, with the same physical course and sky at either budget. Shortening
the deadline does not change the landout floor or success geometry.

The frozen speed checkpoint was installed from a clean clone of the published
branch using the documented uv commands. All three demonstration CSV rows
matched the original evaluation, and all 119 tests present at that revision
passed in the new environment. The canonical and fresh Python environments
also ran four pilots on the first two ranking seeds in each of ten conditions.
All 80 initial fingerprints and 79/80 terminal outcomes matched. Four endpoint
records differed. In those four cases the original applied controls reproduced
the full flight length in the fresh environment. The same clipped policy actions
were returned for every one of 50,800 original input observations. Small numerical
differences can still change the subsequent closed-loop decisions. [Per-case
runtime comparison, open-loop controls and dependency versions](../docs/overnight-data/runtime-replay.md)

### Faster finishes after training on ground clearance

At 500k steps, the seed 7902 strong-clearance checkpoint completed 51/80
development courses, including 47 that stayed at or above 300 m. The capped
reference completed 38 with 34 above reserve. The new pilot gained 18 courses
and lost five. On the 33 courses both finished, it averaged 7.5 fewer minutes
in flight, 5.7 fewer minutes circling and 9.9 fewer kilometres flown. The mean
paired elapsed-time ratio was 0.966. On the 37 finishes shared with the warm
start, it took 5.6% less time and circled 10.4 minutes less. The similar
completion count of the earlier wind-trained policy hides quite different
flights. Each pilot completed nine courses the other missed.

The four successful reserve breaches lasted up to 171 s continuously. The
lowest true altitude on any of the four was 170 m, only 20 m above landout.
All five courses the capped pilot completed and this pilot missed count as
failures. The paired GIFs reuse the already illustrated 134 km low-clearance
flight and 103 km windy regression. The first took 180 minutes at a minimum of
591 m for the new pilot, versus 251 minutes and 171 m for the wind-trained
pilot. On the second the new pilot landed out at 96 minutes after reaching
three of five points. The capped pilot finished at 146 minutes.
[Matched comparisons](../docs/overnight-data/clearance-candidate-ranking.json) ·
[Every low spell on successful flights](../docs/overnight-data/clearance-trained-low-spells.json)

All three clearance weights used the same 500k-step PPO continuation, starting
from seed 1030 at 500k. These runs used unit discount and fresh critics, with a
clearance deduction from the terminal payoff on successful flights. Fixed-budget
screening on 24 other courses gave 15 vs 15 finishes for strong vs zero weight
at seed 7901, and 16 vs 12 at seed 7902. The 80-course results above were used
in checkpoint selection. Two new training seeds, 9301 and 9302, repeat both
weights without entering the candidate pool. [Training commands](../docs/overnight-data/training.csv) ·
[Screening results](../docs/overnight-data/terminal-clearance-development.json)

### Bank or target speed in the slower diversion pilot

The 53-finish diversion policy and the separately frozen 45-finish speed policy
can be flown with their bank and target-speed outputs exchanged. Matched
development flights compare both originals, exact swaps and single-policy
approximations on the same 48 courses. The approximations fit one output row
on 8,192 training observations and check another 8,192 observations from a
different seed. The other output stayed bitwise identical on those observations.
The initial training command failed at import before producing a checkpoint
or a flight. The corrected entry point ran from its pinned checkout. A numeric
cross-check reproduced both fitted parameter sets and their clipped outputs
exactly on all check observations. [Auxiliary training commands](../docs/overnight-data/auxiliary-training-commands.csv)

The clearance-trained policy also landed out on all 29 no-lift courses through
measured July horizontal wind profiles. The greatest net shear contribution
was 14.4 m of energy height and the mean drag loss was 887.7 m. On eight
changing-sky ranking flights with lift, zeroing the delivered reward and adding
an independent energy ledger reproduced the original fingerprints, outcomes,
durations, low-time totals and turnpoint counts. The maximum cumulative
energy-balance residual was 6.2 × 10⁻¹¹ m. [All 37 flights](../docs/overnight-data/clearance-trained-wind-energy.csv)

### Separate the training sky from the speed response

The original reference skies use a speed controller that can change airspeed by
2 m/s per second and trapezoidally integrates vertical motion. The changing
skies already use the slower 0.8 m/s per second response and exchange altitude
for kinetic energy. A matched flight comparison applies each existing aircraft
response to the same 32 reference-sky ranking launches (eight each in four
conditions) for the capped, warm, frozen speed and strong-clearance policies.
The original response must reproduce the archived fingerprints, physical outcomes,
durations, reserve exposure and circling. The coupled response must preserve
the starting course and weather and pass a stepwise energy balance throughout.

Before observing the flights, the follow-up was set to two matched 250k-step
PPO continuations at seeds 9501 and 9502 if any pilot changes completion
on at least three of the 32 launches or its shared-finish time changes by at
least 5%. Both arms start from clearance seed 7902 at 500k and use the same
mission reward. Only the treatment enables the energy-conserving response
throughout training. Checkpoints use the ordinary frozen scorer on 24 new
development launches before entering the existing ranking process. This
sensitivity study leaves the six final test panels at their registered physics.

### Which missed tasks can another learned pilot fly?

After wave seven, at least one of 36 ranked policies had finished 74 of the
80 development courses and preserved the 300 m reserve on 73. The clearance
pilot missed 23 courses that another policy physically completed. In the
one-thermal-per-km² reference family, all eight courses have a reserve-preserving
flight in the archive. The clearance pilot finished one and the diversion pilot
finished five, all above reserve. A hindsight union counts each course once and
can choose a different pilot after seeing each outcome. Deployable pilots still
fly each course individually. [Per-course-family coverage and score hashes](../docs/overnight-data/wave-seven-task-coverage.json)

A targeted imitation experiment uses the clearance policy as student and the
diversion policy as teacher on 48 new procedural sparse training flights per seed
(9601, 9602). A teacher example must finish, preserve 300 m throughout and
rescue a failed task or beat the student by at least 2% elapsed time. Both fly
from ordinary cockpit observations. Every update is anchored to the student's
own actions. At least three qualifying flights are required to fit a student.
With a fixed 12 imitation epochs, the student then flies a fresh 32-task sparse
comparison and a separate 24-task mixed screen. A student can enter a matched
250k-step PPO continuation only after gaining a sparse finish without losing
a reserve finish or increasing landouts. The mixed screen must retain finishes
and reserve finishes within one, keep low exposure within the existing tolerance
and stay within 5% on shared-finish time. The control starts from the same
parent without teacher updates. The ranking flights supply no training examples.

On the 29 July simulated flights through measured Tampa Bay wind profiles, the
clearance-trained pilot completed 9/29 and preserved reserve on all nine. The
capped and warm references each completed 9/29 with nine above reserve.
The clearance pilot gained one task and lost one against capped PPO. On the
eight shared finishes its mean elapsed ratio was 0.971, with 5.5 fewer minutes
circling. On the same dates with log winds matched at 1 km it finished 13/29,
again matching capped PPO, with ten versus eleven reserve-preserving finishes.
The development ranking gain has not transferred to a higher July completion
count. [Matched wind profiles, results and episode hashes](../docs/overnight-data/clearance-training-july.json)

### Completion and speed without the glide controller

With guidance off for every pilot, the clearance-trained PPO finished 51/80 and
kept reserve on 47. It gained 18 and lost five finishes against the unassisted
capped PPO. Across their 33 shared finishes it took 7.1% less time and circled
7.7 fewer minutes. The learned policy also finished all the same courses after
enabling the final-glide controller. The controller reduced elapsed time by a
further 11.8% and circling by 4.0 minutes on those 51 finishes.
[All weight-by-controller comparisons](../docs/overnight-data/clearance-training-guidance.json)

On 48 fresh development courses, the original diversion pilot finished 32 with
29 reserve-preserving finishes. Directly giving it the speed pilot's bank
command saved 20.7 minutes of circling on shared finishes but reduced completions
to 24, including 22 above reserve. Swapping only the target-speed command
finished 27, including 25 above reserve. Fitting the bank command into one
action-head row recovered 30 finishes, 25 above reserve, and took 15.4% less
time on shared finishes. Both projected students missed the preset criteria
for a PPO continuation. [Originals, direct swaps and projections](../docs/overnight-data/action-channel-development.json)

The first sparse discovery scoring command requested a shifted ranking panel.
The frozen evaluator rejected the invocation before running a flight because
it accepts shifted seeds only on its discovery screen. The dedicated
`sparse_discovery.py` entry point runs the originally specified 32 fresh
starts against the same archived flight engine with reward hidden and leaves
the official panel definitions intact.
The discovery runner's first launch then encountered a missing reporting
module in the original flight-engine checkout. It now writes its receipts with
the Python standard library. Both startup failures occurred before simulation.

### The clearance pilot loses nine completions when speed changes cost altitude

On the 32 matched reference-weather courses, 22 of the clearance pilot's flights
finished and maintained reserve with the original aircraft response. With the
changing-sky response in the very same weather, it finished 13 and maintained
reserve on 12. It gained one and lost ten finishes. The capped reference changed
from 19 to 16, the warm start from 22 to 20 and the speed alternative from 22
to 19. Across all 80 development courses, combining these new flights with the
unchanged 48 already energy-coupled flights gives 42 finishes for both candidates,
40 for the warm reference and 35 for capped PPO. The clearance pilot's time
ratio versus capped on shared finishes rose from 0.966 to 0.984. These are
development conditions. [Matched 32-course experiment](../docs/overnight-data/static-airframe-development.json) · [All-80 comparison](../docs/overnight-data/all-coupled-development.json)

Two controls change together in the original switch. The speed command responds
more slowly, and the vertical integration charges kinetic-energy changes against
altitude. The matched training experiment passed its predeclared trigger. A
separate diagnostic crosses both acceleration limits with both vertical updates
for the capped and clearance pilots on the same 32 reference starts. It first
requires both original aircraft responses to reproduce their archived endpoints.
The two new combinations are diagnostic flights with frozen weights. They
supply no training examples and have no role in final checkpoint selection.

A fixed indicated-altitude offset also removed part of the clearance-trained
pilot's development advantage. At −25 m, zero and +25 m offsets it finished
42, 51 and 43 of the same 80 starts. It maintained the true 300 m reserve on
38, 47 and 42 finishes. True terrain clearance and the benchmark deadline used
the original values in all runs. The zero-offset replay reproduced the original
outcomes, times, clearances and turnpoint progress before interpretation.
[Instrument, standalone and July development checks](../docs/overnight-data/clearance-cockpit-development.json)

Both original-response and coupled-response training continuations at 250k are
also evaluated under the coupled aircraft itself. Seeds 9501 and 9502 and
both arms are included regardless of their ordinary screening scores. Each
model flies the original 32 reference-sky starts and 32 fresh starts in the
same four families at a seed shift of 86,000,000. The original clearance parent
flies both sets as a reference. The second set measures transfer beyond the
particular courses that exposed the sensitivity. The policy, training budgets
and aircraft-response settings were fixed before inspecting these comparisons.
The 0.8 m/s² speed limit is a simulator assumption. This experiment does not
fit that number or the commanded-speed controller to an actual ASK-21 flight.

With the original vertical update, slowing the speed response changed the
clearance pilot from 22 to 19 finishes and capped PPO from 19 to 19 on 32
reference-weather starts. At the original 2.0 m/s² response limit, changing
only the vertical update reduced each pilot's count by 13, to nine and six.
Under both changes together the counts were 13 and 16.
[All four combinations, safety outcomes and matched trials](../docs/overnight-data/aircraft-response.md#which-part-of-the-response-changed-completion)

Five of 48 matched sparse training flights at seed 9601 supplied qualifying
demonstrations. Each was a reserve-preserving rescue. On 32 new sparse
starts the fixed imitation student finished ten with nine above reserve, against
four with three above reserve for the original policy. Seven courses improved
and one regressed. On 24 other mixed starts the student finished 15 versus 12
and took 4.0% longer on eleven shared finishes. It entered the matched PPO
continuation. [Training and development outcomes by seed](../docs/overnight-data/sparse-rescue-development.json)

### Matched seeds and failure modes

- A second sparse imitation seed selected ten reserve-preserving demonstrations,
  including five rescues. On the same 32 development starts its student finished
  13, with 12 above reserve. The parent finished four with three above reserve.
  On the separate mixed screen it finished 17/24 versus 12/24 and took 0.9%
  longer on eleven shared finishes. Both independent training seeds passed the
  fixed criteria. The physical starts used to compare the two students are shared.
- The whole-flight policy gradient used 743,921 and 656,223 environment steps.
  At the fourth update it finished 27 and 32 of the same 48 courses versus
  23 and 25 for PPO controls with 745,472 and 663,552 steps. The starting
  policy finished 31. Its second seed's extra finish came with one fewer
  reserve-preserving finish and 6.0% longer elapsed time on shared completions.
  [Matched whole-flight outcomes](../docs/overnight-data/whole-flight-development.json)
- Training with a random altimeter offset at seed 9001 finished 34/48 at
  −25 m versus 23 for the matched control, but 24 versus 29 at +25 m. At
  seed 9002 the figures were 27 versus 26 at −25 m and 34 versus 26 at +25 m.
  Nominal counts were 30 versus 30 and 29 versus 28. The benefit varied with
  the training seed and the sign of the error.
  [All offsets and seeds](../docs/overnight-data/altimeter-training-development.json)
- On the first 64 weak-orbit trials, leaving after one weak orbit reduced
  shared circling by 6.2 minutes and dropped completion from 36 to 34.
  On a second set of 64 it increased completion from 31 to 38, with 2.6 fewer
  minutes circling on shared finishes. Neither exit rule met all predeclared
  criteria on either set. [Turn interventions](../docs/overnight-data/orbit-exit-development.json)
- At a fixed 250k training steps, both coupled-aircraft training seeds finished
  15/24 on the ordinary mixed screen. Both original-response controls finished
  19/24, against 18/24 for the starting pilot. The separate transfer test flies
  these same weights under the coupled aircraft to measure deployed performance.
  [Matched 250k controls](../docs/overnight-data/static-airframe-training.json)

### Does the clearance reward reproduce?

The exact 500k-step strong-clearance continuation was repeated twice from the
same parent. Both repetitions also trained the zero-weight control with the
same training seed. Every setting, source revision and input checkpoint was
checked. The repetitions were excluded from checkpoint selection. Each row
uses the same 80 ranking launches, so the rows are independent training seeds
evaluated on a shared course set.

| Training seed | Finishes, zero → strong | Reserve finishes, zero → strong | Strong / capped elapsed ratio on shared finishes |
|---|---:|---:|---:|
| 7901 | 44 → 43 | 37 → 38 | 0.954 |
| 7902 (selected) | 43 → 51 | 39 → 47 | 0.966 |
| 9301 (repeat) | 38 → 46 | 32 → 42 | 0.981 |
| 9302 (repeat) | 46 → 44 | 42 → 39 | 0.973 |

The strong weight gained eight completions in two seeds and lost one and two
in the other seeds. The selected 51/80 was the largest outcome of the four.
All four strong checkpoints were faster than capped PPO on their respective
shared completions. [Complete matched training comparisons](../docs/overnight-data/clearance-recipe-repetitions.json)

Training on shorter deadlines also varied by seed. At 375k steps, seed 9101
finished 33/48 versus 30 for its control at normal deadlines but 26 versus
32 when the deadline was shortened by 20%. For seed 9102 the comparisons were
29 versus 34 at normal deadlines and 31 versus 26 at shorter deadlines.
[Results at both deadlines](../docs/overnight-data/clock-curriculum-development.json)

At 250k steps both original-response and all-coupled training continuations
improved on the initial pilot under the energy-exchanging aircraft. On the fresh
32 courses that initial pilot completed 14. The two coupled-training continuations
finished 17 and 20, versus 16 and 23 for their same-seed original-response
controls. The intervention improved completion in one seed and reduced it in
the other. [Both test cohorts and every flight](../docs/overnight-data/aircraft-response.md#does-training-with-the-coupled-response-recover-the-loss)

All six fixed sparse training outputs also receive a descriptive replay on the
80-course ranking set. This includes both 12-epoch imitation students and the
250k PPO student and control from each seed. The set was used to select the
original parent. These additional measurements have no independent nomination
or checkpoint-selection role. Only the original supervisor's scoring procedure
can advance a candidate to confirmation.

The sparse gains did not carry over to higher overall ranking completion.
The two fixed imitation students finished 49/80 and 41/80 versus 51/80 for
their parent. After 250k PPO steps the students finished 45 and 46 versus 43
and 45 for matched continuations without imitation. Reserve-preserving finishes
were 41 and 41 versus 38 and 40. On finishes shared with the starting pilot,
the PPO students took 7.7% and 9.6% more time. Training improved the targeted
sparse screen at a cost elsewhere. [All six fixed checkpoints](../docs/overnight-data/fixed-sparse-ranking.json)

### Independent confirmation and frozen candidates

At 09:54:45 UTC on December 13, the supervisor locked the strong-clearance PPO
checkpoint from seed 7902 at 500k steps. The search had finished ten waves and
ranked 47 checkpoints. On 144 independent confirmation courses this policy
finished 83 and preserved 300 m throughout 76. Capped PPO finished 76 with
65 above reserve, and the warm start finished 67 with 55 above reserve. The
candidate gained 18 finishes and lost 11 versus capped. On their 65 shared
finishes it took 1.3% less time and circled 4.9 minutes less. This confirmation
set selected the model. The frozen speed nomination remains seed 711 at 375k.
[Hashes, timestamps and all confirmation results](../docs/overnight-data/general-nomination.json) ·
[Exact training ancestry](../docs/overnight-data/reproduce-selected.md)

After persisting the checkpoint and nomination file, the supervisor passed the
lock timestamp twice to its event logger and exited. The watchdog restarted it
from the persisted state. The model and configuration hashes match the original
lock, and the recovery proceeded directly to sealed scoring. The source now
writes the lock timestamp as a distinct event field and can complete an
interrupted publication without duplicating the event or replacing the nominee.

### Sealed shifted courses

The general nominee completed 92/210 shifted tasks with 82 reserve-preserving
finishes, against 88/75 for capped PPO and 93/84 for the warm reference. Its
average true time below 300 m per launch rose to 179.7 s from 162.0 s for capped
and 150.4 s for warm. Against capped it gained 27 finishes and lost 23, with
65 shared finishes. On those it took 0.6% less time and circled 2.1 fewer
minutes. The paired 95% interval for elapsed ratio was 0.968–1.021. The speed
nominee finished 89/210 and preserved reserve on 86. It took 2.3% less time
than capped on their 67 shared finishes. Both nominees missed the predeclared
shifted-panel requirements against the warm reference.

The general nominee finished 14/30 long tasks versus nine for capped and 13
for warm. In the sparse group it finished 7/30, and in combined stress
1/30 with zero reserve-preserving finishes. These groups show where the
development gain failed to generalize. [Every condition, exact paired outcomes and intervals](../docs/overnight-data/heldout-general.json)

On the prespecified first five shifted starts per family (35 total), standalone
general PPO completed 18, speed PPO 15 and each reference 13. The counts were
the same for each pilot with final-glide guidance enabled. Guidance cut the
general nominee's mean paired elapsed time by 14.6% on shared completions.
The GIF compares unassisted PPO policies on seed 4901003, the shared finish
nearest their median time ratio. Both finish in about 34 minutes. Their minimum
altitudes of 253 and 281 m both breach the desired reserve.
[Unassisted comparisons](../docs/overnight-data/unassisted-comparison.json) ·
[Matched flight replay](../docs/media/overnight_general/locked-unassisted.gif)

### Core courses and transfer beyond the scored task families

On the 360 sealed core tasks the general nominee finished 220 with 198
reserve-preserving finishes, 138 landouts and two timeouts. Capped PPO finished
210 with 189 above reserve. The warm reference finished 214 with 198 above
reserve. On 167 finishes shared with capped, the general nominee took 2.9%
less time and spent 5.3 fewer minutes circling. The corresponding values
against warm were 5.2% and 8.9 minutes on 170 shared finishes. It gained 53
and lost 43 finishes against capped (two-sided paired sign p=0.358). The
completion gain on core does not meet the statistical decision threshold.

The supplemental frozen aircraft test repeated the development sensitivity on
32 new physical launches. Switching to the coupled response reduced general
finishes from 21 to 15, capped from 20 to 16, warm from 18 to 15 and speed
from 19 to 16. Under the coupled response the speed nominee and capped PPO
each stayed above reserve on all 16 finishes. The speed nominee took 10.6%
less time and circled 6.8 fewer minutes on their 13 shared finishes.
[Every aircraft-response pair](../docs/overnight-data/locked-response.md)

In a GPS-derived comparison, the locked general pilot spent a median 45.7% of
eligible track time circling versus 47.7% for the speed nominee, 49.0% for capped
and 42.6% in 11 native one-second competition recordings from Nitra. The
general pilot's median straight ground speed was 92.5 km/h versus 111.5 in the
recordings. The eligible simulated sets contained 17, 16 and 18 tracks out of
35 respectively. The aircraft, weather, terrain and tasks differ between
simulation and competition. [Paired sampling and field measurements](../docs/overnight-data/locked-flight-behaviour.md)

The frozen speed nominee completed 193/360 core tasks with 166 reserve-preserving
finishes and 167 landouts. Its time ratio against capped was 0.969 on 155 shared
finishes, with 4.1 fewer minutes circling. It gained 38 finishes and lost 55.
The general nominee's shared-finish time ratio versus capped was 0.971 (paired
95% interval 0.944–0.995). [All four frozen core pilots and per-condition outcomes](../docs/overnight-data/heldout-core.json)

Two post-lock repetitions using the complete original 500k training command
finished 40/80 and 46/80, with 36 and 38 reserve-preserving finishes. The
original selected instance finished 51/80 with 47 above reserve. The first
replication runner reconstructed its command from an option list. Verification
caught four mismatched settings affecting critic initialization, warm-up, the
mission objective and the terminal clearance weight. The two reported repeats
replayed the original invocation at seeds 18001 and 18002. The source now
uses the recorded command on its first attempt, serializes concurrent retries
and publishes the replication manifest after the scored replays complete.

The first discordant core flights are both from the realistic boss family.
On seed 39002 (135 km), capped PPO landed out at 171.0 minutes. The locked
general pilot finished at 186.3 minutes with a minimum altitude of 461 m.
On seed 39004 (65 km), the general pilot circled for 4.3 minutes and landed
out, while capped circled for 16.6 minutes and finished with 494 m minimum
altitude. On the shared finish nearest the median time ratio, seed 47004
(107 km), the general pilot finished in 119.2 minutes versus 124.7 and spent
28.6 versus 28.0 minutes circling. [Scored episodes and GIF hashes](../docs/overnight-data/core-replay-cases.json)

Against the original scripted thermal pilot with the same final-glide controller,
the general nominee completed 220 versus 104 core tasks and 92 versus 92 shifted
tasks. On the 68 shifted courses both finished, PPO circled 21.0 fewer minutes
and took 4.2 fewer minutes overall, but flew 2.4 km farther. Its mean straight,
on-course share was 29.7% versus 54.2% for the script. On a representative 60 km
course the agent's reduced circling came with an extra 24 km and a longer task
time. [Definitions, both panels and matched flight replay](../docs/overnight-data/straight-course.md)

### End of the overnight window

The campaign completed ten search waves and 208 PPO runs with 90,718,208 PPO environment steps, including repetitions. All four frozen pilots flew 1,014 scored flights apiece across six registered panels. The general and speed promotion assessments are **research candidate only** and **research candidate only** respectively. The timed post-lock set contributed 52 additional blocks. The general pilot completed 774/1248 starts, capped completed 726 and warm completed 735 on the same courses. [Final decision](../docs/overnight-data/decision.md) · [Complete training commands](../docs/overnight-data/training.csv) · [Verification and exceptions](../docs/overnight-data/qualification.json)

The final clean-package verification exposed a cache-sensitive lift limiter in
two demonstration durations. All finishes and landouts agreed. Single-kernel
restoration isolated the discrepancy to the cached bank limiter. Eager float64
compilation with the flight kernel's arithmetic and no disk cache reproduced
the original times in both cache states. The frozen weights and registered
benchmark scores retain their original identities.
[Reproduction, isolation and repair](../docs/overnight-data/runtime-replay.md#final-package-and-lift-kernel-cache-check)

### Final aircraft replay check

The strict float64 bank limiter reproduced the scoring-engine endpoints on 80 of 80
starts across four frozen pilots. The exact seeds, model and result hashes, outcome
and elapsed-time pairs are in [the replay check](../docs/overnight-data/final-shipping-kernel.json).
