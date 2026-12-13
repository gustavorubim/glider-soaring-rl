# Thermal centering, adaptive control and paired PPO training

**Promote the combined tracker and adaptive bank controller as the next research baseline.** It uses the packaged Completion network with whole-route guidance. The tracker estimates where to center a climb. The adaptive controller smooths the rest of the pilot’s bank commands. The existing default remains available unchanged. No fine-tuned weights are required.

[Watch the three-way replay](combined.mp4) · [Watch the narrow thermal](encounter.mp4) · [View all training comparisons](results.png)

## Independent confirmation

After the first controller and training experiments, we froze the tracker and tested it with and without adaptive bank control on **120 additional matched courses**. These are new weather and task draws. Each of the three configurations flew every course.

| Controller | Finishes | Always ≥300 m and finished | Landouts | Rapid reversals/min | Median longest straight stretch | Time on shared finishes vs original |
|---|---:|---:|---:|---:|---:|---:|
| Original | 54 | 50 | 66 | 13.30 | 84 s | — |
| Tracker alone | 64 | 60 | 56 | 11.71 | 236 s | +2.5% |
| **Tracker + adaptive** | **66** | **63** | **54** | **3.17** | **383 s** | **+9.4%** |

There were no timeouts. The hybrid finished 18 courses the original missed, lost six and shared 48 finishes. Its completion advantage was **10.0 percentage points** (paired 95% interval +2.5 to +17.5). Its reserve advantage was **10.8 points** (+3.3 to +18.3). It reduced rapid reversals 76.2% and bank travel 55.6%, with less travel on every start. The two-finish difference over tracker alone remains uncertain (−5.8 to +9.2 points). Smoothness is the strongest reason to prefer the hybrid.

| Weather | Original finishes (reserve) | Hybrid finishes (reserve) | Finish difference, 95% interval | Reserve difference, 95% interval | Reversal reduction |
|---|---:|---:|---:|---:|---:|
| Changing, 60 starts | 39 (38) | 44 (43) | −1.67 to +18.33 points | −1.67 to +18.33 points | 74.8% |
| Shifted, 60 starts | 15 (12) | 22 (20) | +1.67 to +23.33 points | +1.67 to +25.00 points | 77.6% |

Both panels met the prior behavior thresholds. The changing panel cleared the −2 point margin by only 0.33 points. Ten starts per family give limited precision. Many-turnpoint performance rose from 10 to 15 finishes across 20 starts. Sparse lift remained difficult (3/20 hybrid vs 2/20 original), with one fewer changing-weather sparse finish and one fewer shifted wind finish. All three pilots failed the ten shifted narrow courses. The combination itself has one fresh two-panel evaluation. More independent tests would be needed to claim broad generalization.

**The cost is time in turns.** On the 48 shared finishes the hybrid averaged 3.72 km/h slower, with 9.6 extra minutes of circling by the 35-second heading measure. The stricter bank-based detector found 14.7 extra minutes, including 12.3 extra minutes in turns that gained at least 30 m of energy and 1.7 extra minutes in turns that gained nothing or lost energy. Some climbs may have bought useful reserve. The average all-start deadline fraction was 0.736 for hybrid, 0.727 for tracker and 0.760 for original. Tracker alone is a useful speed comparator.

**Next experiment.** Keep the center estimate fixed and vary when the pilot leaves. Test an early release if the estimated glide margin remains adequate for the next leg and recent climb performance has declined, with a low-altitude recovery override. Evaluate reserve, completion, post-exit returns to the same lift, time in unproductive turns and shared finish speed. Sparse and windy panels should stay separate.

![Shared five-turnpoint course](combined.png)

The 99.4 km course shown above is seed 94150018. The hybrid finished fastest here, despite being slower on average. [A hybrid rescue](combined-gain.png) and [a hybrid landout](combined-loss.png) show opposite outcomes.

Run this [opt-in pilot](../../experiments/fly_hybrid.py) from the project root. Omitting `--compare` flies the hybrid alone. The command saves scored records and telemetry under `experiments/results/hybrid-demo`.

```powershell
uv run python experiments/fly_hybrid.py --compare --level night:many --sky changing --seed 94150018
```

Across all stages the study ran 1,880 full-course simulations (2,623 simulated hours), 2,856 controlled encounters and six PPO fine-tunes. Counts exclude verification replays.

## First panel and training results

![Five controller comparisons plus the exploratory tracker and isolated capture results](results.png)

The first panel used 120 new courses. The trained rows show all three runs in seed order. Each entry is **finishes (reserve finishes)** out of 120. Every failed course was a landout. There were no timeouts.

| Pilot | First run | Second run | Third run | Mean rapid reversals/min |
|---|---:|---:|---:|---:|
| Original Completion | 54 (45) | — | — | 13.35 |
| Original with adaptive bank | 56 (47) | — | — | 3.26 |
| Standard fine-tune | 54 (51) | 60 (48) | 54 (50) | 13.40 |
| Standard fine-tune + adaptive at evaluation | 57 (47) | 60 (48) | 57 (47) | 3.25 |
| Adaptive fine-tune | 55 (52) | 59 (51) | 60 (53) | 3.41 |
| Original with centering assist | 73 (66) | — | — | 12.10 |

**What training contributed.** The two fine-tuning approaches with adaptive deployment each averaged 58 finishes. Training with the controller active averaged 52 reserve finishes, versus 47.3 for standard training with adaptive deployment. The paired difference in reserve was +3.9 percentage points with a 95% interval from −1.1 to +8.9. Compared with the packaged original, the adaptive fine-tunes reduced rapid reversals by 74–75% but took 1.8–5.2% longer on shared finishes. Mean paired course speed fell by 0.24–1.93 km/h. Even the heading-only 35-second measure recorded 2.1–5.3 additional minutes of circling. Smoothing changed the straight stretches more convincingly than the decision to leave lift.

**What centering contributed.** The tracker rescued 22 tasks and lost three, for +15.8 percentage points in completion (95% interval +9.2 to +23.3). Reserve improved by 17.5 points (+9.2 to +25.8). On the 51 shared finishes it took 4.7% longer and lost 1.79 km/h. On the extra narrow-weather set original finished one of 40 and tracker finished zero. Neither maintained reserve on a finish. The tracker recorded a sustained turn gaining ≥30 m on 32 of 40 starts, up from 21. Success in a single column still left substantial difficulty completing the route.

[Watch the training comparison](circuit.mp4) · [Course tracks](circuit.png) · [Adaptive win](gain.png) · [Adaptive loss](loss.png)

## Why a different thermal controller helped

![Relative paths and energy during a narrow lift encounter](encounter.png)

[Watch the synchronized thermal replay](encounter.mp4)

At 100 m radius, the pilot with access to the true thermal center captured 40 of 40 approaches at each of three target orbit sizes. The two packaged Completion variants captured none. This isolated a control and sensing opportunity without any change to lift strength, drag or turn limits.

I then built a cockpit-only tracker and repeated the comparison on 40 different approaches per radius. At 100 m it triggered on 34 approaches, captured 32 and gained an average 54.1 m of energy by 120 s. Original Completion lost 58.8 m. Each of the three adaptive fine-tunes captured zero at this radius. The tracker stayed inactive in all 40 blank trials. These trials were short with light winds. Longer turbulent flights may give more false cues.

| Radius | Original | Adaptive at evaluation | Adaptive fine-tunes | Tracker |
|---|---:|---:|---:|---:|
| 100 m | 0 | 0 | 0 / 0 / 0 | 32 |
| 120 m | 24 | 26 | 27 / 27 / 26 | 37 |
| 140 m | 38 | 39 | 40 / 40 / 39 | 40 |
| 180 m | 40 | 40 | 40 / 40 / 40 | 40 |

### Does the pilot know when to leave?

In the separate context drills the same 24 approaches were repeated for each of 11 configurations. Counts below describe repeated runs over those approaches. They are correlated.

| Start | Outbound leg | Captures / 264 | Mean seconds under route guidance |
|---|---:|---:|---:|
| 800 m | 9.5 km | 197 | 0 |
| 800 m | 35 km | 264 | 0 |
| 1,500 m | 9.5 km | 0 | 179 |
| 1,500 m | 35 km | 182 | 0 |

None of the 643 captured encounters met our departure criterion by 180 seconds. The high, short route looked decisive because automatic route guidance took over after the first step. Elsewhere, prolonged circling may be rational while the lift persists. A longer test with weakening lift and alternative climb opportunities would reveal more about exit timing. No human GPS or instrument tracks were available in the checkout, so the flight-behavior metrics remain simulation proxies.

## How to interpret the comparisons

### Cross-country protocol

Six fine-tunes started from the same eight-frame Completion parameters. A fresh PPO optimizer trained each pilot for 131,072 steps, 16 rollouts of 4 × 2,048 steps, 6 epochs per rollout, minibatches of 256 and a learning rate of 0.00001. The existing energy reward, observation, route guidance and aircraft were identical. Curriculum was `currhard` with shifted weather. Paired seeds were 87110000, 87120000 and 87130000. Within each pair only [bank response](../../experiments/phase_bank.py) differed. Different actions can produce different episode lengths and later draws. These are short fine-tunes. The final step of every run was evaluated, with no checkpoint selection.

The primary experiment scored **1,320 new flights**. At each of 120 starts we flew two frozen-parent controls and nine trained configurations. Each standard fine-tune ran with original bank response and again with adaptive response. Each adaptive fine-tune ran with adaptive response. Thus comparing adaptive training to a standard pilot with adaptive response isolates training exposure at the same deployment setting. Comparing it to standard training and standard deployment tests the whole change.

- **Changing weather** used 10 starts each in ordinary, sparse, wind, easy, many-turnpoint and long tasks. **Shifted weather** used ordinary, sparse, wind, narrow, many-turnpoint and combined. Both cover out-and-returns and multi-leg circuits. Task mixes differ. Compare pilots on identical starts within each panel.
- **Scoring** uses deterministic policy actions with route guidance, the benchmark's independent audit and one-second traces. A reserve finish requires staying at or above 300 m throughout. Roll travel and rapid reversals use achieved bank during policy control. A reversal requires successive changes of at least 10° in opposing directions. A lower all-start deadline fraction is better. Every unsuccessful flight costs a full deadline. Time and speed changes use shared finishes, so compare those alongside landouts and timeouts.
- **Uncertainty** uses 20,000 paired bootstrap samples within weather panel and family. [Main estimates](effects.csv) first average training replications within a start. This avoids counting one course three times. They quantify variation across courses conditional on these networks. [Per-run estimates](paired.csv) show training variation. Small counts and multiple exploratory comparisons limit generalization.
- **Promotion** follows the [earlier plan](../generalist-review/PLAN.md). On each of the two panels, require 95% paired lower bounds above −2 percentage points for both completion and reserve completion, replicated improvement in the behavior target (25% fewer rapid reversals), and investigate meaningful family regressions. The new pilots compete against original Completion.

### Three diagnostic experiments

We used 180-second simulated encounters with a single drifting unmarked column 250 m ahead on the first outbound leg. Initial airspeed was 25 m/s. Nominal peak lift was 2.4 m/s. Lift persisted throughout. Capture required at least 30 m of net energy gain relative to launch, including kinetic energy expressed as height, and ≥270° of net heading change in the preceding 30 s at the same instant in the first 120 s. The three sets used separate seeds.

1. **Physics reference, 600 flights.** On 40 approaches per radius, three diagnostic reference pilots knew the drifting core's location and tried to fly 45, 55 or 65 m circles. Original and adaptive Completion received normal observations. Same dynamics and speed response for all five. The reference is deliberately privileged. Its success demonstrates feasibility in these conditions.
2. **Decision context, 1,056 flights.** All eleven configurations faced the same 24 approaches at four combinations of height and route length. We used an unmarked 180 m column and scaled the top to 2.75 times starting altitude to equalize the initial vertical lift factor. The later vertical gradients differ. The wind drift reference stayed fixed. We counted a departure proxy after capture when the pilot flew within 20° of the outbound heading with bank below 15° for ten consecutive seconds. Three minutes tests early decisions, not eventual departure over an entire climb.
3. **Cockpit-only tracking, 1,200 flights.** Six pilots faced 40 matched approaches at each of four radii plus 40 blank encounters per pilot. Offsets were −60, −30, 0, 30 and 60 m, with wind settings of 0 and 2 m/s and four draws per combination. The blank kept the 100 m geometry and set strength to zero. The [tracker](../../experiments/lift_tracker.py) uses the pilot's bank request for turn direction, wind-corrected position history, heading and sensed lift. It estimates the center from recent lift weighted toward stronger readings, compensates partially for instrument lag and targets a 46 m orbit. It has no access to thermal location, radius or future conditions. In these drills it can keep circling as long as the signal persists.

### Full-course tracker check

The [assist](../../experiments/flight_assist.py) was an exploratory follow-up to the isolated result. It uses original Completion plus the tracker, with new engagement below 900 m, handback at 1,150 m, a 150 s limit, a weak-climb check after 40 s and a 45 s cooldown. It yields within 800 m of a waypoint and whenever final-glide guidance takes over. It changes both bank and speed. The [audit](../../experiments/flight_assist_score.py) reconstructs those commands from recorded inputs.

We flew 120 additional tracker courses against the same original flights. Another 40 fresh narrow-weather starts each ran both pilots. The new 80 flights are reported separately. The course weather family samples a distribution of column widths, unlike the single fixed-radius encounters. We did not test this assist in combination with retrained weights.

### Visual selection

The thermal clip shows the 100 m trial nearest the median tracker energy change at 120 s. Positions are plotted relative to the moving column. The pilot uses only its instruments. For full-course clips we use the first training seed, choosing the route nearest the median original duration among non-easy shared finishes with at least two turnpoints. Win and loss stills use the median winning duration in their respective groups. Ties favor the lower start seed. See [course cases](cases.json) and [thermal case](encounter.json).

## Reproduction

Use a clean checkout of this branch and run `uv sync --dev` from the root. The scripts use CPU PPO and one Torch thread per worker. The first six fine-tunes ran concurrently. Large course batches used 20–22 workers. Each run stores local weights and raw telemetry under ignored `experiments/results/train-flight`. Frozen manifests reject changed inputs. The supplied tables and media need no model files to inspect.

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

The [training record](training.json) and [evaluation manifest](manifest.json) identify the exact checkpoints and input hashes. Commit `4dba3db` records the source used to train them. The initial episode-count field read an unused PPO counter. I corrected the counts from each checkpoint’s completed-episode buffer (36–46 entries, below the 100-entry capacity) and updated the trainer to count completed environments directly. This only changed reporting. The original checkpoint hashes remain in the manifest. A fresh training run creates new archive hashes.

- The [first panel](flights.csv) has [per-run results](summary.csv), [family results](families.csv) and [matched estimates](effects.csv).
- The [physics](physics.csv), [decision context](context.csv) and [tracker](tracking.csv) tables contain individual encounters.
- The [assist design](assist.json) maps to [paired effects](assist-effects.csv), [families](assist-families.csv) and [all assisted and original flights](assist-flights.csv).
- The [independent confirmation](confirmation.json) has [360 flights](confirm/flights.csv), [paired comparisons](confirmation-effects.csv), [family outcomes](confirmation-families.csv) and [replay selection](confirmation-cases.json). This final comparison used the original Completion network in all three arms. The two tracker arms share the same centering logic. The hybrid applies adaptive bank response only during normal policy control and clears its bank memory during tracking or guidance. The representative flight also requires tracker activity in the hybrid arm when available.
