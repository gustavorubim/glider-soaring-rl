# Thermal acquisition, centering and departure

**Retain the autonomous PPO checkpoint.** It finished 61 of 120 new courses and stayed at or
above 300 m throughout 57 of them. No added input group matched both counts on average across
three training seeds. This checkpoint is now the default for `eval_model.py` and
`eval_suite.py`. The assisted profile remains available with `--agent completion`.

## Independent test

Each continuation started from the same [basic pilot](../../models/autonomous_pilot/).
Practice repeated training with unchanged inputs. The four other recipes changed only
which cockpit calculations the policy could see. PPO commanded bank and speed throughout.
All 15 runs finished 262,144 additional steps, totaling 3,932,160 transitions. The [protocol](protocol.md)
defines the inputs, training and scoring before test evaluation.

![Performance and seed variation across six autonomous recipes](results.png)

| Policy | Finishes per seed out of 120 | Reserve finishes per seed | Changing | Shifted | Landouts | Deadline cost |
|---|---:|---:|---:|---:|---:|---:|
| Frozen baseline | **61** | **57** | 48/60 | 13/60 | 59/120 | 0.7750 |
| Extra practice | 60, 59, 58 | 54, 50, 53 | 127/180 | 50/180 | 183/360 | 0.7797 |
| Acquisition | 51, 54, 54 | 49, 50, 51 | 120/180 | 39/180 | 201/360 | 0.7987 |
| Centering | 53, 62, 58 | 49, 58, 52 | 127/180 | 46/180 | 187/360 | 0.7853 |
| Departure | 55, 65, 57 | 50, 55, 52 | 130/180 | 47/180 | 183/360 | 0.7744 |
| Combined | 58, 49, 63 | 53, 46, 61 | 123/180 | 47/180 | 190/360 | 0.7876 |

The three results in each seed cell follow training seeds 141110000,
141120000 and 141130000. Every checkpoint flew the **same 120 launches**. There were no
timeouts. Deadline cost charges elapsed fraction of the deadline on a finish and 1 on any
failure. Lower is better. These test seeds differ from the earlier full-budget study.
The two weather panels also differ in course families, so their score difference cannot
be attributed to weather alone.

### Promotion decision

Centering earned the nomination on the separate 24-course validation panel, with mean
cost 0.7581 versus 0.7612 for acquisition, 0.7666 for departure and 0.7837 combined.
The baseline cost was 0.7543. We locked this choice and the middle validation seed of
each recipe before testing. The nominated checkpoint (141110000) finished 53/120 with
49 reserve finishes.

On held-out tasks the centering recipe averaged **2.8 percentage points fewer finishes**
than the baseline (95% interval −10.3 to +4.7), and **3.3 points fewer reserve finishes**
(−10.6 to +3.9). The lower completion bounds were −21.1 points in changing weather and
−3.3 points in shifted weather. Both missed the required −2 point threshold. On matched
successes it averaged 0.46 extra minutes circling in changing weather and 2.47 extra
minutes in shifted weather. Cost also increased against the practice control.

Departure deserves another experiment. Across 152 shared successful run pairs, it
averaged 3.29 fewer circling minutes (95% interval −7.44 to +0.40 minutes for the signed
difference), with a mean elapsed ratio of 0.977 (0.947 to 1.008). It achieved the lowest
point estimate for deadline cost. However, its 177 finishes and 157 reserve finishes
across 360 runs exactly matched extra practice. Its best seed finished 65/120, but choosing
that checkpoint using test performance would bias the comparison.

Intervals resample training seeds and paired courses within family and panel. They describe
three continuations of one parent, with considerable uncertainty. Exploratory contrasts
are unadjusted for multiplicity.

[All 1,920 test flights](test.csv) · [By seed](per-seed.csv) · [By condition](conditions.csv) ·
[Weather panels](panels.csv) · [Paired intervals](pairs.csv) · [Promotion checks](decision.json)

## What did the pilots do in lift?

| Policy | Low encounters captured | Mean thermal lift in turns | Net energy gain in turns | Another turn within 60 s |
|---|---:|---:|---:|---:|
| Baseline | 303/450 | 1.792 m/s | 0.979 m/s | 1,488/1,632 |
| Practice | 880/1,325 | 1.821 | 1.005 | 3,957/4,384 |
| Acquisition | 865/1,331 | 1.833 | 1.018 | 3,790/4,256 |
| Centering | 815/1,211 | 1.783 | 0.965 | 3,698/4,114 |
| Departure | 864/1,371 | 1.822 | 1.009 | 3,835/4,309 |
| Combined | 872/1,315 | 1.791 | 0.979 | 3,859/4,335 |

Acquisition captured 65.0% of eligible encounters below 1,100 m against 67.3% for the
baseline. Its higher energy gain during turns did not compensate for fewer finishes.
Centering did not improve the net climb rate. Energy height includes the airspeed term
so a pull-up alone does not count as gaining energy. The lift field is available only
to the offline scorer. Each policy chose its own path, so these conditional rates
describe the encounters it experienced. [All counts and durations](overall.csv)

### Did the pilot really leave the thermal?

Brief corrections can split a continuous climb into many same-direction runs. After
seeing this in validation, we separately replayed all 480 baseline and departure flights.
The scorer matched their outcomes, launch fingerprints, elapsed times and circling totals.
This diagnostic does not change the selection or promotion rules.

We grouped runs with short gaps, required 20 m of net energy gain per group and measured
returns to circling in the next 120 seconds. We excluded exits without two minutes of
follow-up from those rates and progress calculations.

| Max gap within one climb | Baseline turning again | Departure turning again | Baseline progress | Departure progress |
|---|---:|---:|---:|---:|
| 15 s | 440/836 (52.6%) | 1,110/2,255 (49.2%) | 727 m | 787 m |
| 30 s | 231/730 (31.6%) | 541/1,944 (27.8%) | 971 m | 1,042 m |
| 60 s | 88/670 (13.1%) | 218/1,801 (12.1%) | 1,192 m | 1,237 m |

The departure pilot made more average progress after exit at all three settings. The
size of the difference depends on how a climb is defined. The next turn could be a
new thermal. These are descriptive comparisons of different paths, and a pilot that
leaves too early can still gain short-term progress and land out later. A useful next
test would separate the climb-trend inputs from the glide margins, tracking both
post-exit progress and the reserve on the following leg.

[Replayed flights](departures.csv) · [Exit sensitivity](exit-summary.csv)

## Compare the flights

The first example uses the launch closest to the median baseline duration among tasks
finished by all six representatives. On this 74.2 km out-and-return, the departure
pilot circled for 26.6 minutes against 36.5 for the baseline and arrived 11 minutes
37 seconds earlier. The right inset highlights the uninterrupted circling run with
the greatest energy gain for each pilot. It shows the change in altitude during that run.

![Six full tracks with close-ups of each pilot's strongest turn and height history](routes.png)

[Play the synchronized baseline and centering replay](comparison.gif) · [Flight records](cases.json)

The second example deliberately shows mixed outcomes. Among shifted tasks with at
least three intermediate turnpoints, we chose the closest split of successes and failures
and then the course closest to the median distance of that group.

On the 71.6 km circuit, the baseline rounded all five intermediate turnpoints and
landed out on the final leg. The centering pilot spent 17.9 minutes circling against
10.3 for the baseline and finished in 1 h 15 min 5 s with a minimum height of 372 m.
Practice and combined also finished. This example shows why reducing circling time
alone is a poor objective.

![Six trajectories on a more challenging multi-turnpoint task](shifted-routes.png)

![Synchronized flight comparison of the autonomous baseline and centering pilot](shifted-comparison.gif)

[Flight records](shifted-cases.json) · [First set of traces](tracks.npz) · [Shifted traces](shifted-tracks.npz)

## Reproduce

Run from the repository root after `uv sync --dev`. Use a clean
`experiments/results/thermal-skills` for a fresh study. Worker counts can be reduced.
The first two stages take the most time. Test scoring verifies the frozen nomination.
The original local run started the secondary replay during the independent tests.

```sh
uv run python experiments/thermal_skills.py --workers 15
uv run python experiments/thermal_eval.py both --workers 19
uv run python experiments/thermal_departures.py --workers 4
uv run python experiments/thermal_departures.py --verify
uv run python experiments/thermal_report.py
uv run python experiments/thermal_visuals.py --workers 6 --replay
uv run python experiments/thermal_report.py
uv run pytest -q
uv run ruff check .
```

For the published figures alone, run `uv run python experiments/thermal_visuals.py`.
It reads the archived 1 Hz trajectories and verifies their hashes. The full replay option
requires the locally trained checkpoints and compares every logged score against the
test table. The last report run includes the visual outputs in the manifest.
Only the promoted parent weights are packaged. System and runtime differences can
change closed-loop trajectories.

[Validation results](validation.csv) · [Validation by seed](validation-seeds.csv) ·
[Selection](selection.json) · [Training settings](training.json) · [Manifest](manifest.json)
