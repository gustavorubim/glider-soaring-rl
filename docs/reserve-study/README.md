# Can training teach better thermal departures and altitude management?

**Keep the existing autonomous pilot.** On the first 120 held-out courses, the combination
of both rewards and staged training finished most often. It also spent more time in
weak turns at altitude and took longer on shared successes. The recipe selected in
validation, mixed training, missed the reserve and speed criteria.
In a second set of 120 fresh courses, the apparent completion gain from combining
rewards disappeared. Neither reward consistently improved the specific behavior
it targeted. [Jump to the next experiment](#what-to-try-next).

![Three training seeds for every continuation, with task, altitude and weak-turn results](scores.png)

## What changed

We trained six continuations of the same frozen policy with three seeds each. Each
received 262,144 further steps, totaling **4,718,592 simulator transitions**. The
observation set, aircraft, PPO settings and autonomous control stayed the same. Every
bank and speed command came from the network. All experimental rewards and recovery
starts were confined to training.

* **Practice** repeated the parent's hard curriculum. **Mixed** drew uniformly from
  three training distributions. **Staged** used them in order, starting with easy
  weather and low-altitude recovery, then introducing sparse, windy and combined challenges.
* **Weak** made an unproductive 30-second turn more expensive when high. The cost
  drops to zero below 550 m. The climb estimate accounts for airspeed changes.
* **Reserve** assigned more value to recovering height below 700 m and imposed a
  one-time cost for the first descent below 300 m.
* **Joint** included both rewards. All three reward experiments used the staged schedule.

The mixed and staged runs sampled the same task distributions with different ordering
and exposure. A change of stage waited for the next launch. Across the three training
seeds, staged training without extra rewards spent 38.1%, 33.8% and 28.1% of its steps
in the three stages. Mixed training spent 32.5%, 34.6% and 32.9%. A comparison of the
two schedules therefore includes the effect of different flight lengths.
[Protocol](protocol.md) · [Training exposure and model hashes](training.csv)

## Which pilots finished?

Each triplet is the number of finishes out of 120, in training seed order 151110000,
151120000 and 151130000. A reserve finish stays at or above 300 m throughout. The
reference is one frozen checkpoint. Every run used identical launches across policies.
All 2,280 main test flights ended in a physical finish or landout. There were no timeouts.

| Pilot | Finishes per seed | Reserve finishes | Changing | Shifted | Landouts | Deadline cost |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 64 | 60 | 44/60 | 20/60 | 56/120 | 0.7552 |
| Practice | 62, 61, 60 | 55, 56, 54 | 119/180 | 64/180 | 177/360 | 0.7612 |
| Mixed | 61, 71, 67 | 56, 62, 57 | 132/180 | 67/180 | 161/360 | 0.7445 |
| Staged | 68, 56, 65 | 59, 50, 57 | 129/180 | 60/180 | 171/360 | 0.7619 |
| Weak | 60, 63, 62 | 57, 50, 54 | 120/180 | 65/180 | 175/360 | 0.7615 |
| Reserve | 59, 55, 71 | 53, 50, 61 | 124/180 | 61/180 | 175/360 | 0.7654 |
| Joint | **68, 69, 68** | **60, 60, 62** | 132/180 | 73/180 | 155/360 | **0.7411** |

The smaller validation set covered 36 separate launches. Mixed won among interventions
by mean deadline cost (0.7241 versus staged at 0.7256). The frozen parent scored 0.6954.
Every unsuccessful flight costs 1 and every finish costs the fraction of the deadline
used. Lower is better. We froze all hashes, the nominee and the middle validation
seed of each recipe before testing.

Mixed gained 1.94 points of completion against the parent (95% paired interval −5.83
to +9.73) and lost 1.39 reserve points (−8.61 to +5.83). Its representative checkpoint
finished 67 tasks with 57 reserve finishes, three fewer reserve finishes than the parent.
It missed the required lower bounds in both panels. Mean elapsed ratios on shared finishes
also exceeded one in both panels. **No promotion.**

Joint gained 3.61 points of completion (−3.06 to +10.56) and 0.56 points of reserve
completion (−5.56 to +6.67). Its extra finishes came from the shifted panel, especially
the sparse family. All three seeds together finished 10 of 30 sparse trials, versus 1 of
10 reference launches. Neither joint nor the reference finished a narrow task. The weather
panels also differ in task families, so their contrast cannot isolate weather alone.

On 165 shared successful run pairs, joint flew **3.1% longer** on average and circled
**2.03 minutes more** (−0.62 to +5.25 minutes). The paired bootstrap resamples the three
training seeds and the common courses within each weather and family stratum. The repeated
reference flights do not add independent evidence. All models share one parent. Treat
exploratory comparisons as uncertain, especially after checking several treatments.

[Validation](validation.csv) · [Frozen selection](selection.json) · [Test flights](test.csv) ·
[By seed](per-seed.csv) · [Panels](panels.csv) · [Conditions](conditions.csv) ·
[Paired effects](pairs.csv) · [Decision checks](decision.json)

## Did they learn when to leave?

**The weak-turn cost did not reliably shorten time spent in weak lift.** Compared
with the same staged training without extra rewards, weak increased the prompt exit
rate from 32.5% to 34.0% (difference +1.50 points, interval −2.99 to +5.83). Yet time
in weak turns at or above 900 m rose from 325 to 341 seconds per flight hour.
Joint averaged 371 seconds, compared with 356 for the frozen baseline.

**The height reward alone did not improve recovery.** Reserve recovered to 700 m
after first dipping below 550 m in 103 of 251 flights, against 105 of 257 for staged
training and 36 of 83 for the reference. Joint recovered on 98 of 238 such flights.
Time spent below 300 m averaged 138 seconds per joint flight and 132 for the baseline.
The reference and joint pilots spent 41 and 57 seconds per flight hour respectively
in weak turns below 550 m. Accepting weak lift low can be useful, but this study
does not establish that the extra time improved recovery.

A prompt exit ends a circling group within 30 seconds of its first weak signal at
or above 900 m. Groups allow pauses of up to 30 seconds between circling runs.
The signal requires a recent net turn of at least 270°, at least 15° of bank and
less than 0.55 m/s of energy gain over the last 30 seconds. These rates condition on
encounters along each pilot's path. The same weather can expose different pilots to
different lift. [Counts, exposure and recovery](overall.csv)

## Did the apparent gain repeat?

We chose joint for this extra comparison after inspecting the main test. We then froze
the same three checkpoints and evaluated 120 new courses from seed bases 157110000
and 158110000, using the same weather panels. This checks generalization to new flights
only. The extra comparison did not reopen the promotion decision.

| Pilot | Finishes per seed | Reserve finishes | Changing | Shifted | Landouts | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 61 | 53 | 39/60 | 22/60 | 59/120 | 0 |
| Joint | 53, 63, 60 | 49, 55, 50 | 118/180 | 58/180 | 184/360 | 0 |

Joint averaged **58.7 versus 61 finishes** (difference −1.94 points, interval −9.44
to +5.83). Across 147 shared successful run pairs, the mean elapsed ratio was 1.036
(0.996 to 1.076) and joint circled 1.65 minutes longer (−1.80 to +5.52). In shifted
weather, the apparent completion advantage of 7.22 points became a deficit of 4.44
points. Neither estimate rules out equal performance.

Average time below 300 m increased from 142.5 to 172.5 seconds per flight. Joint left
32.4% of its eligible weak-turn groups promptly against 29.7% for the baseline, but it
spent 381 versus 375 seconds per flight hour in weak turns at altitude. More prompt
exits did not amount to less total weak turning. Low-altitude recovery rates were 32.9%
and 34.5%, respectively.

[All 480 follow-up flights](followup.csv) · [Per-seed results](followup-seeds.csv) ·
[Panel results](followup-panels.csv) · [Paired intervals](followup-pairs.csv)

## What to try next

Train on short decision scenarios before another full cross-country fine-tune. Sample
real baseline encounters with weakening lift across several altitude bands, including
poor alternatives and strong headwinds. At the same simulated state, compare the
consequences of leaving now versus staying for one more turn. Use matched weather
and measure progress, height and landouts over the next leg. Use those comparisons
to train the policy's value estimates while keeping the pilot's inputs and actions
unchanged. Verify the result on separate full tasks with the same reserve criteria.

The reason for using a longer horizon is visible here. Across the primary test, no
eligible high weak-turn signal was followed by a drop below 300 m within 120 seconds.
That particular statistic cannot distinguish a good departure from one that spends
the last useful height several minutes later. A fixed penalty for continuing to turn
also cannot tell whether the next patch of lift is reachable.

## Synchronized flights

The replays use the middle validation seed for each recipe. They are illustrations from
the main test. Every replay was checked against its logged scores. Maps in each pair
share a scale. The graph highlights weak turns at altitude in orange. The band marks
the region below 300 m. The aircraft freezes on reaching its recorded endpoint.

On a 73.8 km shifted-weather course, joint finished 8 minutes 38 seconds earlier
and circled 5 minutes 25 seconds less. Both stayed above 700 m. This is the median
baseline time among shifted courses that both representatives finished. Their mean
result across shared finishes went in the other direction.

![Shared flight with the frozen pilot and both rewards](joint.gif)

* [Weak-lift example](weak.gif) · Both pilots finished the 137.3 km windy task. The
  penalized pilot spent 1,157 seconds in high weak turns versus 724 for staged training.
  We picked the median staged weak-turn duration among shared finishes with eligible signals.
* [Altitude-buffer example](reserve.gif) · On the 65.4 km sparse task, staged training
  finished and the buffer pilot landed out. The example is the middle course length
  among shifted starts with different reserve outcomes.
* [Validation nominee](shifted.gif) · On a 106.0 km combined challenge, mixed training
  finished and the baseline landed out. The example is the middle course length among
  shifted starts with different finish outcomes.

## Reproduce

Use a fresh study folder under `experiments/results/reserve-study` for new training.
Commands run from the repository root. Each worker uses one Torch thread.
For the published figures alone, run `uv run python experiments/reserve_visuals.py`
without `--replay`. That mode uses the archived 1 Hz traces after checking their hashes.

```sh
uv sync --dev
uv run python experiments/reserve_train.py --workers 18
uv run python experiments/reserve_eval.py both --workers 20
uv run python experiments/reserve_report.py
uv run python experiments/reserve_followup.py --workers 20
uv run python experiments/reserve_visuals.py --replay
uv run python experiments/reserve_report.py
uv run pytest -q
uv run ruff check .
```

The last report pass includes the replay files and follow-up results in the
[manifest](manifest.json). Experimental weights remain in the ignored local results
directory. Only the existing baseline is packaged. All results are simulator outcomes.
