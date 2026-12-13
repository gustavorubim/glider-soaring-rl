# Review of the held-out task set

The held-out condition sweep has 17 buckets of 30 tasks each (seeds 30000 + 1000 k). This page asks, for
each one, whether it is a realistic soaring condition and whether it can be flown in this simulator. It
then splits the sweep into a **core** set (12 buckets, 360 tasks, the headline benchmark) and a **stress**
set (5 buckets, 150 tasks, reported separately). The bucket definitions and seeds do not change.
`experiments/eval_suite.py --set core` and `--set stress` run them; `CORE_BUCKETS` and `STRESS_BUCKETS`
are in `soaring_rl/envs/task_generator.py`.

No bucket has zero thermals. The sparsest is `dens_0.12`, 0.12 thermals per km². Every agent finishes
0 of its 30 tasks.

## What the simulator's sky is like

The numbers below come from the simulator and from [thermal_realism.md](thermal_realism.md).

- **Sink.** The ASK-21 sinks 0.68 m/s at 24 m/s in straight flight (L/D 35). Circling at 30 to 40° bank
  at 20 m/s, it sinks 0.74 to 0.90 m/s, on a 48 to 71 m radius.
- **Thermal strength.** Thermals are lognormal around 1.2 m/s, clipped to 0.2 to 2.4 m/s. Lift is
  strongest at 40 % of the thermal's height and falls to zero at its top, 2 to 3 km. A median thermal
  circled at 71 m therefore gives about +0.3 m/s net at 1000 m and nothing by about 1500 m. A strong one
  (2 m/s) gives about +1 m/s and tops out near 1900 m.
- **Climb rate.** The trained agents average about 0.9 m/s while circling. That is a modest real day:
  club pilots see about 1 to 2 m/s on good days.
- **Usable thermals.** About 35 % of thermals are 1.4 m/s or stronger, which is the "usable" fraction
  used below.
- **Clouds.** 70 % of thermals have a cloud, placed with about 400 m of error. That is larger than a
  150 m thermal. 30 % more clouds mark nothing. The cloud map covers about 10 × 10 km ahead of the glider.
- **Time limit.** The limit is the task distance at 25 km/h, at least 2 h (12 h at most in the length
  buckets). The simulator has no daily cycle: thermals work for as long as the task lasts.
- **Glide range.** From 1000 m the glide range in still air is about 29 km, and from 1500 m about 46 km.

Published spacing of good thermals is about 2 to 4 km (convective cell size 1.5 zi, cloud streets 2 to
6 zi, for zi 1.5 to 2.5 km; see thermal_realism.md). That means 0.06 to 0.25 good thermals per km². With
35 % usable, it corresponds to 0.2 to 0.7 simulated thermals per km² in total.

## Bucket by bucket

Finished out of 30 on the same tasks, all run on the same workstation.

- **Pilot** is the scripted thermalling pilot used for the demos.
- **Main** is `cloud_map_agent`.
- **#9** is `cloud_map_agent_course`.
- **#10** is `cloud_map_agent_ft`.
- **#12** is `cloud_map_agent_cap`.

| Bucket | Setting | Realistic? | Feasible here? | Pilot | Main | #9 | #10 | #12 | Set |
|---|---|---|---|---|---|---|---|---|---|
| boss | 1.5 to 2.5 per km², 150 m, wind 0 to 3, 50 to 150 km | Yes. Allen's density for zi 2 to 2.5 km; a good day | Yes | 4 | 13 | 12 | 20 | 23 | core |
| dens_2 | 2 per km² | Yes, a good day (usable spacing about 1.2 km) | Yes | 4 | 12 | 15 | 18 | 20 | core |
| dens_1 | 1 per km² | Yes, an average day (about 1.7 km) | Yes, hard | 2 | 3 | 2 | 6 | 7 | core |
| dens_0.5 | 0.5 per km² | Yes, a below-average day (about 2.4 km, inside the 2 to 4 km range) | Yes, hard: 3 finishes by #10 | 0 | 0 | 0 | 3 | 1 | core |
| dens_0.25 | 0.25 per km² | Weak day (about 3.4 km). Real task setters shorten tasks on such days; here the task stays 50 to 150 km at 25 km/h | Barely: 1 finish in 150 agent flights | 0 | 0 | 0 | 0 | 1 | stress |
| dens_0.12 | 0.12 per km² | Very weak or blue day (about 5 km), same task length | No finishes by any agent | 0 | 0 | 0 | 0 | 0 | stress |
| width_100m | 100 m radius at 2 per km² | No. A 100 m radius is Allen's size for zi 1 to 1.5 km, where thermals come 4 to 9 per km², not 2; the pairing is off | Marginal: net climb about +0.1 m/s in a median thermal at 45° bank | 1 | 1 | 2 | 4 | 4 | stress |
| width_250m | 250 m radius | Yes (Konovalov: usable widths 250 m to 1.6 km) | Yes | 22 | 23 | 29 | 18 | 28 | core |
| width_450m | 450 m radius | Yes, the wide end | Yes | 30 | 24 | 27 | 17 | 28 | core |
| wind_0 | calm | Yes | Yes | 5 | 17 | 13 | 25 | 27 | core |
| wind_2 | 2 m/s at 10 m, about 4 m/s aloft | Yes, a common day | Yes | 4 | 7 | 13 | 16 | 19 | core |
| wind_4 | 4 m/s at 10 m, about 8 m/s (29 km/h) aloft | Yes, a breezy but normal soaring day | Hard: 1 to 3 finishes | 0 | 1 | 3 | 3 | 1 | core |
| wind_6 | 6 m/s at 10 m, about 12 m/s (43 km/h) aloft | Rare for cross-country in a two-seat trainer. Thermals drift as intact columns, while real ones bend and break up in that shear | Barely: 1 finish | 0 | 0 | 0 | 0 | 1 | stress |
| km_50 | 45 to 55 km | Yes | Yes | 17 | 15 | 18 | 19 | 22 | core |
| km_100 | 90 to 110 km | Yes | Yes | 3 | 9 | 15 | 22 | 22 | core |
| km_200 | 180 to 220 km, about 8 h | Yes, a long summer day | Yes | 0 | 8 | 11 | 18 | 13 | core |
| km_300 | 270 to 330 km, about 11.7 h | No. It needs about 12 h of continuous thermals, longer than a soaring day; real 300 km flights take 4 to 6 h at 50 to 75 km/h on strong days | Yes in the simulator (no daily cycle): up to 15 finishes | 0 | 7 | 11 | 15 | 10 | stress |

**How "feasible" was checked.** The glide range (about 29 km from 1000 m) is many times the distance to
the nearest clouded usable thermal, which is about 3 km even at 0.12 per km². So no bucket is impossible
on glide range alone. What makes the sparse buckets hard is finding a 150 m core from a cloud placed with
400 m of error, and then climbing it.

The scripted pilot is not a useful upper bound. Even with perfect cloud cues (every thermal marked,
exact position and strength, no dead clouds) it finishes 4 of 30 boss tasks, the same as with real cues,
and 0 of 30 at 0.5 per km² and below. Its limit is centring and climbing, not finding. So the "feasible"
column uses the physics above and whether any agent has finished such a task.

## Results on the two sets

| Agent | Core, finished of 360 | Crashed | Timed out | Stress, finished of 150 |
|---|---|---|---|---|
| Scripted pilot | 91 | 260 | 9 | 1 |
| main (`cloud_map_agent`) | 132 | 197 | 31 | 8 |
| #9 (`cloud_map_agent_course`) | 158 | 183 | 19 | 13 |
| #10 (`cloud_map_agent_ft`) | 185 | 129 | 46 | 19 |
| #12 (`cloud_map_agent_cap`) | 211 | 132 | 17 | 16 |
| **#14 (`cloud_map_agent_fs8`, added later)** | **231** | 102 | 27 | **20** |

On the core set, paired on the same tasks (only the other agent finished / only #12 finished):

| Against #12 | Only the other | Only #12 | Two-sided sign test |
|---|---|---|---|
| main | 22 | 101 | p = 3e-13 |
| #9 | 36 | 89 | p = 2e-6 |
| #10 | 45 | 71 | p = 0.02 |

On the stress set no agent finishes more than 19 of 150, and the differences between agents are not
significant.

## What did not change

The bucket definitions, seeds and the 17-bucket total stay as they were, so every earlier number can
still be compared. Validation (seeds 100000+ and 200000+) uses six hard buckets plus width_450m and
km_200 (see EXPERIMENTS.md); it never touches the held-out seeds.

Two things are realistic in spirit but simplified:

- **Climb rates.** They are those of a modest day, even in the good-day densities.
- **Time limits.** They do not scale with the day.

Changing either would change every bucket, so both are left as they are and noted here.
