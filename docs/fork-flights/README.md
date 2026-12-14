# Can counterfactual thermal decisions improve autonomous flight?

**Keep the packaged autonomous pilot.** It completed 64 of 120 unseen tasks
and kept the 300 m reserve on 58. Every one of the 12 fine-tuned policies
finished fewer tasks. The selection made before testing, the 2-minute pilot,
passed only two of the 12 [promotion checks](decision.json).

[Five futures from one thermal](fork.gif) · [Shared finish](shared.gif) ·
[Different outcomes](split.gif) · [All diagnostic encounters](outcomes.png)

![Performance and variability across training seeds](scores.png)

## Full flights from launch

The same 120 courses were used for every policy, split equally across changing
and shifted weather. Each continuation row pools three training seeds. The
baseline flew each course once. Counts below are raw totals. No flight timed
out. A reserve finish stayed at or above 300 m throughout. Cost is the fraction
of the deadline used, charging the full deadline for any failure.

| Pilot | Finishes / starts | Reserve | Landouts | Cost | Shared time vs baseline | Circling vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous baseline | 64 / 120 | 58 | 56 | 76.23% | — | — |
| Extra practice | 171 / 360 | 151 | 189 | 78.49% | +1.0% | +0.7 min |
| 2-minute labels | 167 / 360 | 151 | 193 | 78.83% | +0.7% | +0.2 min |
| 8-minute labels | 171 / 360 | 162 | 189 | 79.15% | +4.4% | +3.5 min |
| Learned values | 160 / 360 | 142 | 200 | 80.53% | +4.1% | +3.0 min |

Time and circling compare only pairs in which both finished. Cost includes all
starts. The 2-minute pilot's completion difference was **−6.9 percentage points**
(95% paired interval −15.0 to +1.9). Its reserve difference was −6.4 points
(−15.3 to +3.1). The data cannot rule out a material regression. Versus extra
practice the finish difference was −1.1 points (−8.6 to +6.7). Ordinary PPO
continuation also lost performance, so this study cannot attribute the whole
decline to imitation.

| Nominee vs baseline | Changing | Shifted |
|---|---:|---:|
| Finish difference, points | −7.2 | −6.7 |
| Reserve difference, points | −3.3 | −9.4 |
| Shared finish comparisons | 100 | 44 |
| Time difference | −0.3% | +2.9% |
| Circling difference | −0.91 min | +2.77 min |

The nominee did fly slightly faster and circle less on shared changing-weather
finishes. Both benefits disappeared in shifted weather. Its locked seed
165120000 recorded 51 finishes and 42 reserve finishes. One eight-minute seed
managed 61 reserve finishes, but completed only 62 tasks. No post-test seed
substitution. We used 6,000 paired bootstrap draws over training seeds and
courses within weather and task family. Repeated flights on a course do not
count as independent weather samples.

[Flight records](test.csv) · [Overall](overall.csv) · [Seeds](per-seed.csv) ·
[Weather](panels.csv) · [Conditions](conditions.csv) · [Paired intervals](pairs.csv)

## Autonomous replays

Both comparisons use the locked representative and recheck every saved flight
metric against its scored row. These are descriptive examples selected after
scoring. Orange marks weak turns at or above 900 m. The shaded band is below
300 m. A weak turn is a 30-second net turn of at least 270° with at least
15° current bank and less than 16.5 m of energy-height gain.

**Shared finish.** Flight 168160034 was closest to the median time ratio of
shared finishes. Over 150.2 km the nominee took 57 seconds longer and spent
111 seconds more circling. Both maintained the reserve.

![Two policies on the same 150 km task](shared.gif)

[Still](shared.png) · [Flight records](shared.json) · [Traces](shared.npz)

**Different outcomes.** Flight 169160010 is closest to the median distance of
shifted-weather courses where only one pilot finished. The baseline completed
114.4 km and stayed above 410 m. The nominee landed out after 1 h 07 min.

![Different outcomes in shifted weather](split.gif)

[Still](split.png) · [Flight records](split.json) · [Traces](split.npz)

## What happens if we change one decision?

The baseline reached a qualifying turn on 41 of 48 fresh diagnostic launches.
At its first such turn we copied the complete simulator, random generators,
sensor pipeline and stacked history five ways. We checked that the unmodified
copy reproduced the source trajectory exactly. At each shared scoring horizon
we checked random streams, thermal strengths and drift. Different paths through
the same sky encounter different air. Training maneuvers use cockpit readings
and return control to the baseline within 130 seconds.

![Outcomes of the five alternatives on every qualifying diagnostic flight](outcomes.png)

| First decision or selection rule | Finishes / 41 | Reserve / 41 | Saved vs baseline | Lost vs baseline |
|---|---:|---:|---:|---:|
| Baseline | 22 | 21 | 0 | 0 |
| Leave now | 23 | 19 | 6 | 5 |
| One more orbit | 19 | 18 | 4 | 7 |
| Two more orbits | 25 | 21 | 6 | 3 |
| Seek 80 m, capped at 90 s | 21 | 19 | 4 | 5 |
| Pick using actual 2-minute outcomes | 22 | 21 | 2 | 2 |
| Pick using actual 8-minute outcomes | 24 | 23 | 3 | 1 |
| Predict from the cockpit | 23 | 21 | 2 | 1 |
| Pick using actual lowest task cost | 30 | 24 | 8 | 0 |

Twenty encounters had at least one success and one failure. In 23 the two
horizons preferred different decisions. Two extra orbits gained three net
finishes but zero net reserve finishes. A fixed departure rule could sacrifice
flights the original pilot completed. The table describes a single change in
each flight. It cannot establish an optimal strategy for repeated decisions.

The cockpit row averages the three training-only estimators on the unseen
initial instrument history, picks once, then uses that maneuver and the parent.
The task hindsight row chooses the lowest deadline cost with perfect knowledge
of those five outcomes. The two horizon rows also use future information.
**None of these rows is an autonomous test score for the trained policies.**

[Case outcomes](probe.csv) · [Selections](probe-choices.csv) · [Rule comparisons](probe-summary.csv)

### One decision at 620 m

![One thermal and five matched continuations](fork.gif)

On flight **163110004**, seeking an additional 80 m scored best after two
minutes and led to a landout. Leaving immediately scored best after eight
minutes. Two more orbits finished 8 minutes 18 seconds sooner than leaving
immediately. The top row stops at two minutes so the maneuver stays visible
as the bottom row follows the rest of the task. Playback accelerates after
two minutes. This is the first seed with a two-versus-three outcome split
and different finish outcomes for the two preferred maneuvers.

[Still](fork.png) · [Decision metadata](fork.json) · [Traces](fork.npz)

### What did the trained policies do at those exact turns?

We ran a separate exploratory check with each frozen model starting from the
same 41 cockpit histories. Each took control for up to eight minutes. Replaying
the baseline matched its previous trace at every step. This check was added
after training and played no part in model selection or promotion.

| Pilot | Circling in first 2 min | Circling in 8 min | Progress in 8 min | Height change | Any time below 300 m |
|---|---:|---:|---:|---:|---:|
| Baseline | 62 s | 193 s | 3.69 km | +64 m | 12.2% |
| Extra practice | 59 s | 199 s | 3.60 km | +76 m | 12.2% |
| 2-minute labels | 60 s | 207 s | 3.60 km | +72 m | 10.6% |
| 8-minute labels | 70 s | 225 s | 3.64 km | +59 m | 11.4% |
| Learned values | 66 s | 218 s | 3.57 km | +69 m | 10.6% |

The 2-minute pilot turned slightly less at first but spent another 14 seconds
circling on average over eight minutes versus the baseline. The 8-minute pilot
gave up progress and height while spending 31 seconds longer circling. These
small, selected samples do not establish general reserve protection.

[Restarts](transfer.csv) · [Averages](transfer-summary.csv)

## How the policies learned

We started from the [packaged autonomous checkpoint](../../models/autonomous_pilot/run.json).
All deployment runs use its eight-frame instrument and cloud history, aircraft,
reward-free scoring and original actuators. The network chooses bank and speed
at every second. No scripted maneuver, extra sensor or teacher controls a
scored flight.

1. **Collect.** From 144 teaching launches, 135 produced 469 decisions. We
   targeted recent sustained turns with a weak 12-second average after seeing
   some positive climb. This is an imperfect proxy for deteriorating lift.
   Only 41 starts were below 550 m, 109 were between 550 and 900 m, and 319
   were at least 900 m. Low-altitude decisions are underrepresented.
2. **Compare.** Score each of five futures after 120 and 480 seconds on
   progress, energy, a reserve crossing and terminal outcomes. Require a
   0.4 km-equivalent improvement to switch. The two horizons disagreed on
   251 of 469 decisions. The short rule kept the baseline 307 times and
   the long rule 192 times.
3. **Estimate.** For the learned-value version fit five small networks to
   clipped eight-minute advantages with a robust loss. Group all decisions
   from a flight in the same one of five folds. Generate each training label
   out of fold using only the initial cockpit history. Fit separate full-data
   estimators for the diagnostic comparison.
4. **Imitate and fine-tune.** Sample every third second of up to 72 seconds
   of the chosen maneuver. Move 65% toward its action target, penalizing
   departures from the parent on regularly spaced samples of the teaching
   flights. Use 128 actor updates followed by ordinary PPO. Extra practice
   skips imitation. Every recipe gets 196,608 PPO transitions per seed,
   **2,359,296 total**. Counterfactual data generation and imitation cost
   extra compute. These are warm starts with a common parent.

The two-minute method ranked first among the three interventions on 36
validation launches (cost 0.7680, versus 0.7926 for eight minutes and 0.8034
for learned values). Practice scored 0.7638 and the baseline 0.7619.
We locked the median validation seed for each method and checkpoint hashes
before running test flights. Three training seeds and the small number of
distinct weather launches limit precision. Labels also bundle turn duration,
speed and the exit maneuver. They cannot isolate the causal effect of one
more turn at constant speed.

[Protocol](protocol.md) · [Teaching scores](teach.csv) · [Altitude mix](encounters.csv) ·
[Training records](training.csv) · [Validation](validation.csv) · [Selection](selection.json)

## Next experiment

Keep the matched restart harness. Use more low-altitude cases and sample
multiple plausible future atmospheres consistent with the same instrument
history. Learn the distribution of task completion, reserve and elapsed time
for each option. Test whether measured MacCready settings, observed lift trend
and timely weather improve that forecast on unseen days. Compare before and
after PPO to distinguish poor decisions from losing the learned behavior
during further training. Require the same autonomous full-task checks.

## Reproduce from the repository root

```sh
uv run python experiments/fork_flights.py teach --workers 20
uv run python experiments/fork_flights.py probe --workers 8
uv run python experiments/fork_train.py --workers 12
uv run python experiments/fork_eval.py both --workers 20
uv run python experiments/fork_transfer.py --workers 4
uv run python experiments/fork_report.py
uv run python experiments/fork_visuals.py --replay
uv run python experiments/fork_report.py
uv run pytest -q
uv run ruff check .
```

The second report pass includes the media and selected traces in the
[manifest](manifest.json). Use a fresh results directory when inputs change.
Run the visuals command without `--replay` to use the archived trajectories
without training. The remaining raw snapshots and experimental checkpoints
stay under ignored `experiments/results/fork-flights`. One CPU thread per
worker. All findings describe this simulator.
