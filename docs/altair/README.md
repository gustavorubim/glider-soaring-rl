# Direct PPO · Instruments, network size and simulator robustness

[Interactive replay](replay.html) · [Per-seed results](paired.csv) · [Study rules](protocol.md) · [Offline repeat](../../experiments/README.md#direct-ppo-and-instrument-robustness)

**Keep Autonomous and Cockpit SAC as the packaged pilots.** Mixed PPO
still has the most regional finishes. The 128-unit student came closest
among the new models and had the most reserve finishes, but it spent
nearly 18 extra minutes circling on shared finishes with Autonomous.
None of the seven new recipes met the [promotion criteria](gates.csv).

![Completion, reserve and seed spread across the five comparison panels](scorecard.png)

## Regional results

Each checkpoint flew the same 82 simulated 60 km tasks. Finish counts
are shown separately in seed order. The other counts pool starts for
that row. A reserve finish requires at least 300 m throughout. Every
failure was a simulator floor exit. There were zero timeouts.

| Pilot | Finishes per seed | Completion | Reserve finishes | Floor exits | Paired finishes | Δ km/h | Δ circling, min |
|---|---|---:|---:|---:|---:|---:|---:|
| Autonomous | 36 | 43.9% | 24/82 (29.3%) | 46 | 36 | — | — |
| Cockpit SAC | 40 | 48.8% | 24/82 (29.3%) | 42 | 24 | −0.16 | +0.4 |
| Strategic PPO | 43 / 42 / 36 | 49.2% | 72/246 (29.3%) | 125 | 70 | +1.30 | −0.6 |
| Mixed PPO | 40 / 42 / 42 | 50.4% | 77/246 (31.3%) | 122 | 71 | +1.50 | +0.3 |
| Basic | 36 / 36 / 35 | 43.5% | 63/246 (25.6%) | 139 | 71 | +0.12 | +0.7 |
| Polar netto | 33 / 34 / 28 | 38.6% | 61/246 (24.8%) | 151 | 62 | +0.16 | +0.1 |
| Instruments | 31 / 36 / 32 | 40.2% | 60/246 (24.4%) | 147 | 59 | −0.03 | +1.0 |
| Integrated | 32 / 42 / 38 | 45.5% | 68/246 (27.6%) | 134 | 70 | +0.89 | +0.0 |
| Width 128 | 40 / 39 / 42 | 49.2% | 78/246 (31.7%) | 125 | 72 | −2.53 | +17.8 |
| Width 256 | 35 / 41 / 39 | 46.7% | 71/246 (28.9%) | 131 | 74 | −1.55 | +15.7 |
| Width 512 | 38 / 39 / 33 | 44.7% | 62/246 (25.2%) | 136 | 67 | −2.39 | +11.3 |

Course speed and circling deltas compare only tasks that the pilot
and Autonomous both completed, averaging the differences within each
training seed and then across seeds. Each row has a different set of
common finishes. The same Autonomous flight can be paired three times.

### What changed?

1. **Reconstructing netto.** Relative to Basic, replacing the simulator's
   indicated netto with a polar estimate cost 4.9 percentage points
   of completion. With the extra cockpit inputs it gained 5.3 points.
   The average effect was +0.2 points (95% interval −5.1 to +5.5).
   We can train using the reconstructed signal. We have little evidence
   that the change by itself improves flying.
2. **Direct cockpit control.** Adding the full instruments cost 3.3
   points with simulated netto and gained 6.9 with reconstructed netto.
   The average effect was +1.8 points (−3.7 to +7.3). Integrated was
   the strongest direct continuation. Its 42-finish seed also had a
   counterpart with only 32. Its reserve rate trailed Autonomous.
3. **Network size.** The 128-unit model gained 2.4 points over the
   distilled 256 (−4.1 to +8.9). The 512 lost 2.0 (−8.9 to +4.5).
   Even the 256-unit student circled much longer than the continued
   256. The extra circling is common to the distilled pilots, so width
   alone is a poor explanation. The 128-unit model's advantage over
   Autonomous was +5.3 points (−5.3 to +16.3) and its difference from
   Mixed was −1.2 (−9.3 to +6.5).
4. **Simulator sensitivity.** Narrower thermals with variable density
   reduced completion for every family. They cost Autonomous two of
   four finishes and Mixed eight of twelve on the matched subset.
   Changing the thermal field can also make tasks harder. This test
   cannot isolate a hidden information leak. With all changes together,
   the 128-unit model fell from 16/33 to 1/33 and Integrated from
   17/33 to 1/33. The changed readings and conditions exposed broad
   fragility. No family exceeded 9.1% on this small combined test.

![Change in completion under each simulator shift](robustness.png)

See the [paired changes](effects.csv) for individual gains and losses.
On the separate fading test, only one of 462 new-policy flights
finished. On legacy scenarios the best new completion count was
37/72 for width 256 versus Autonomous's 13/24. Neither result
supports promotion. Keep Integrated as an instrument test case and
compare the distilled pilots before and after PPO to locate when the
extra circling appears.

### Watch the flights

[![Matched ground tracks and altitude histories](flights.png)](replay.html)

Open the [offline replay](replay.html) and toggle any of the eleven
pilots. On February 23 the Instruments pilot climbs again and finishes
while Basic and Autonomous hit the floor. On February 6 the 128-unit
student drops below 300 m before recovering, while the 512-unit model
finishes above reserve. The August example is the only combined-shift
finish for Autonomous. These [four cases](examples.json) deliberately
favor disagreements. They use the first training seed of each family
and five-second samples from the scored flights.

## Which tasks belong in the benchmark?

The original [weather screen](../../experiments/season.py) rejected 19
of 60 dates. It checks forecast boundary-layer depth, heating, wind
and usable hours, then sets launch time, deadline and turnpoint count.
The main test fixes distance at 60 km for all 41 accepted dates. It
excludes artificial lift decay, equipment faults, altered aircraft
parameters and legacy tasks. Those remain separate tests. Mixed training
still includes difficult synthetic scenarios.

After seeing the primary results, we added a stricter comparison to
ask which tasks a pilot might choose. This is exploratory and cannot
change the frozen promotion decision. [All 60 decisions](schedule.csv)
use the [previously frozen forecasts](../stride/options.csv). They
have no access to any scored flight or later weather cycle.

1. Use the existing weather screen.
2. Check 40, 60 and 80 km where the time window permits. Require both
   packaged pilots' predicted 20th percentiles to meet Stride's thresholds
   for a finish (50%) and a finish with continuous reserve (35%).
3. Decline the date if nothing qualifies. This removes the old fallback
   to 40 km on poor forecasts. Otherwise maximize the smaller of the two
   expected completed distances and break ties by shorter distance.
   All policies receive the same task, including both packaged pilots.

That leaves **24 of 60 dates**. We keep the full fixed-distance comparison
and score the same 24 dates twice, first at 60 km to isolate date selection
and again at the forecast distance to isolate task length. The latter
declares 40 km ten times, 60 km eleven times and 80 km three times.
Every declined date, floor exit and timeout earns zero distance.

Across all 29 checkpoints, someone finished 76 of the original 82
scenarios, including **all 48** on the stricter dates. On 45 of those
48 someone also kept 300 m. Of the other 34 scenarios, 28 had a finish.
This diagnostic uses outcomes only after selection. It does not label
those six unresolved tasks impossible or suggest one pilot finished
every flight. The selection rule relies on imperfect forecasts fitted
to the packaged pilots. Use this comparison for simulation research only.

![Date selection versus forecast-based distance](planning.png)

| Pilot | 41 days, 60 km | 24 days, 60 km | 24 days, sized | Sized with reserve | Sized floor exits | Km per offer, original → sized |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous | 43.9% | 50.0% | 27/48 (56.3%) | 18 | 21 | 18.00 → 12.00 |
| Cockpit SAC | 48.8% | 64.6% | 33/48 (68.8%) | 21 | 15 | 20.00 → 15.33 |
| Strategic PPO | 49.2% | 66.0% | 96/144 (66.7%) | 60 | 48 | 20.17 → 14.50 |
| Mixed PPO | 50.4% | 67.4% | 97/144 (67.4%) | 64 | 47 | 20.67 → 14.56 |
| Basic | 43.5% | 52.8% | 83/144 (57.6%) | 56 | 61 | 17.83 → 12.39 |
| Polar netto | 38.6% | 45.1% | 83/144 (57.6%) | 58 | 61 | 15.83 → 12.67 |
| Instruments | 40.2% | 50.7% | 86/144 (59.7%) | 54 | 58 | 16.50 → 12.89 |
| Integrated | 45.5% | 57.6% | 79/144 (54.9%) | 50 | 65 | 18.67 → 12.00 |
| Width 128 | 49.2% | 65.3% | 98/144 (68.1%) | 61 | 46 | 20.17 → 14.89 |
| Width 256 | 46.7% | 60.4% | 91/144 (63.2%) | 59 | 53 | 19.17 → 13.89 |
| Width 512 | 44.7% | 54.9% | 86/144 (59.7%) | 54 | 58 | 18.33 → 13.00 |

There were no timeouts. [Per-seed results](planning.csv) include speed,
circling and altitude on common finishes. Changing dates accounted for
most of Cockpit's increase. Changing distance added two finishes and
two reserve finishes. Every pilot earned less distance per offered date
than with the original screen. Report this stricter panel alongside
the fixed benchmark. The original 41-day test remains useful for
checking whether controllers improve on marginal days.

## How the experiment works

Each new pilot commands bank and target speed directly every simulated
second. The four continued policies start from the same Autonomous weights.
At initialization the instrument columns have zero influence on the
actions. No external controller chooses where to turn, when to leave
a thermal or what speed to fly.

| Direct variant | Vario | Active inputs per frame |
|---|---|---|
| Basic | Simulated gross and netto | 63 |
| Polar netto | Gross plus nominal sink to estimate netto | 63 |
| Instruments | Simulated gross and netto | 114 |
| Integrated | Gross plus nominal sink to estimate netto | 114 |

The glider polar uses measured airspeed, bank and altitude to estimate
positive sink. The reconstructed channel adds that sink to indicated
gross climb. This substitution happens **before** any filtering, history
or thermal calculations. Gross climb is still a simulated lagged,
noisy total energy measurement. There is no pitot, pressure or IMU
hardware model here.

All pilots retain the original 14 basic values and 49 noisy visual cells.
Basic and Polar keep 25 zero slots, giving 704 positions over eight frames.
The two enhanced policies replace padding with 44 instrument values
and seven launch-context values for a total of 912 positions. The
instrument feed includes freshness, GPS, energy height, MacCready,
speed-to-fly, glide margins, climb history, estimated wind and filtered
thermal centering. It simulates packet loss and automatic or preset
MacCready settings. The original basic inputs are unchanged apart from
the specified netto replacement. The launch context uses the early weather
cycle and task details. Legacy starts use a fixed development forecast.

### Training and architecture

All 21 runs used 262,144 transitions with four simulator lanes and
32 rollouts of 8,192 transitions. Each rollout used six epochs, 1,024
samples per minibatch and a learning rate of 0.00001. Training alternates
four seasonal, three regional and three legacy starts per block of ten.
Regional draws use 2023 weather. The training seeds are 451000000,
452000000 and 453000000. The [training log](training.json) includes
actual start counts and checkpoint hashes. Use every final checkpoint.

Changing network width prevents direct weight transfer. For a fairer
comparison, all three sizes first imitate the same [65,536 observations](samples.json)
from the frozen Autonomous pilot, then use the same PPO budget as the
continued policies. The actor and critic each have two hidden layers.
The imitation stage trains action means and standardized values for 60
epochs and restores the teacher's action standard deviation and the
original value scale. [In-sample action errors](initial.json) averaged
0.143, 0.125 and 0.098 for widths 128, 256 and 512. The width comparison
therefore includes differences in how well each model learned to imitate
the teacher. Compare with the distilled 256 model within this group.
Basic provides a separate check on the cost of replacing the parent
with a distilled student.

### GPU use

The RTX 4070 handled distillation and all PPO updates. CPU workers ran
the simulator and action inference. The learner copied its updated
weights back after each rollout. All workers used one Torch thread.
The [microbenchmark](timing.json) timed 36 optimization steps after
six warmups on synthetic resident minibatches of 1,024 observations.

| Width | CPU, one thread | RTX 4070 |
|---|---:|---:|
| 128 | 29.1 ms | 5.9 ms |
| 256 | 57.1 ms | 5.4 ms |
| 512 | 156.6 ms | 7.2 ms |

PPO updates including weight transfer took 6.5% of summed training worker
time. The benchmark excludes rollout collection and simulator evaluation.
No full CPU-only control run was timed.

### Validation and scope

This study reuses four frozen references from [Stride](../stride/README.md).
The paired comparisons use the same dates, weather draws and routes as
that study. The 82 regional scenarios come from 41 accepted 2025 dates,
with two thermal draws per date. Confirmation uses six 2024 dates.
Fading uses 22 starts from the first accepted date in each month with a
launch. Legacy includes 24 changing or shifted synthetic tasks. These
are regression comparisons on known panels. They cannot establish
generalization to new regions or unseen forecast dates.

The physical audit checks ordered waypoint crossings, energy balance,
floor exits and the deadline independently of shaped reward. Reserve
requires finishing without ever dipping below 300 m. Average training
seeds and simulator draws within each date before bootstrapping 10,000
date samples. The [95% intervals](intervals.csv) describe variation across
the dates for these particular trained policies. They do not correct
for multiple comparisons. The two packaged pilots have one checkpoint
each. The other nine pilot families each use three seeds.

### Simulator audit

For each of 11 primary scenarios, the same [parameter draw](perturbations.json)
is applied across all pilots. The unit of comparison is the paired
unmodified flight. The stress tests are additional simulator hypotheses.

- **Noise** adds a per-flight climb bias within ±0.35 m/s, airspeed bias
  within ±1 m/s, and independent measurement noise to gross, netto,
  altitude, airspeed and wind.
- **Delay** holds back vario and wind by two to five seconds. Consumers
  that check timestamps can expire a reading.
- **Clouds** retains each grid cell with probability 0.30–0.65 and
  introduces one false cue. The cell mask changes each minute.
- **Thermals** scales nominal radius by 0.60–0.85 and density by
  0.75–1.15. This changes the generated thermal field itself.
- **Drag** increases the actual zero-lift drag coefficient by 8–23%.
  The indicated polar stays nominal.
- **All shifts** applies all five changes together.

No perturbation tells the policy its name or parameters. These results
can expose simulator dependencies but cannot prove that no shortcuts
remain or predict real flight safety. All models remain simulation-only.

[Commands and seeds](../../experiments/EXPERIMENTS.md) · [Manifest](manifest.json)
