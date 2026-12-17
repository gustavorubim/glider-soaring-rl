# Can the World pilot cope with harder weather?

[Design](design.md) · [Frozen inputs](freeze.json) · [Reproduction](reproduction.md) · [Original results](../README.md)

**Use [wide.pt](../../../models/world/wide.pt) for the next simulator experiments.**
The wider training recipe improved stress finishes in all five training seeds
and passed the promotion rule. Keep [pilot.pt](../../../models/world/pilot.pt)
for historical comparisons. Keep ground calibration optional. Leave the
shared diversion controller enabled. The largest remaining gap is performance
when lift is uncertain.

## What held up on fresh weather

The [lock](freeze.json) fixed the recipe, weights, sources and weather before scoring.
The confirmation archive contained 64 new NOAA HRRR dates from 2022 in Florida,
Georgia, Texas and Illinois. The existing launch filter yielded tasks on 63.
We scored 4,096 paired starts per panel and pilot, using previously unseen dates
in familiar regions. The two panels share starts. These percentages describe
simulated flight under this launch filter, with no real-world landing data.

| Confirmation outcome | Original, five seeds | Wider, five seeds | Paired change (95% interval) |
|---|---:|---:|---:|
| Normal completion | 81.37% | 81.65% | +0.27 points (−0.68 to +1.25) |
| Normal with 300 m reserve | 75.39% | 75.96% | +0.58 (−0.33 to +1.51) |
| Stress completion | 26.60% | 27.46% | **+0.86 (+0.11 to +1.60)** |
| Stress with 300 m reserve | 22.08% | 23.10% | **+1.02 (+0.15 to +1.79)** |
| Stress field miss | 6.62% | 6.72% | +0.10 (−0.52 to +0.74) |

On common finishes, the mean normal speed change was −0.22 km/h (−0.52 to +0.06)
and extra circling averaged 0.29 min (−0.08 to +0.68). In stress they were
−0.07 km/h (−0.70 to +0.50) and +0.12 min (−0.47 to +0.75).
The normal-weather advantage remains uncertain. The stress miss estimate
passed the 0.5-point limit on the mean, but its interval still allows a
larger penalty. Each interval resamples days and training seeds.

| Panel and recipe | Field in range | Field missed | Timeout | At least one override |
|---|---:|---:|---:|---:|
| Normal, original | 18.33% | 0.29% | 0.010% | 19.78% |
| Normal, wider | 17.99% | 0.35% | 0.015% | 19.57% |
| Stress, original | 66.77% | 6.62% | 0.010% | 62.37% |
| Stress, wider | 65.81% | 6.72% | 0.010% | 62.02% |

The designated seed 4 checkpoint finished 82.13% of normal tasks and
26.95% under stress. Its parent achieved 80.91% and 25.59%. On the
same starts the tuned conventional pilot finished 69.43% and 23.05%.
The privileged reference with the true lift map finished 87.23% and
44.85%. It provides a diagnostic of what better lift information might
buy, with different weights and privileged inputs. It cannot establish a
performance ceiling or isolate the effect of adding one sensor.

Seed 4 gained 391 stress finishes and lost 335 against its parent, a net
56 additional finishes. Its 713 common finishes were 0.91 km/h slower on
average. Of 3,048 stress tasks the original seed 4 failed, the privileged
pilot completed 933. All 12 standard-instrument entrants failed 1,769.
That last group may contain exceptionally difficult tasks and common pilot
weaknesses. These results do not prove those tasks impossible.

### Was it the wider weather or just more training?

The confirmation compared the wider pilots with their parents only. After it was opened, we flew the
equal-budget PPO control on the same 2022 tasks. This could not change the promotion.

| Confirmation outcome | Original | Extra PPO | Wider | Wider minus extra PPO (95% interval) |
|---|---:|---:|---:|---:|
| Normal completion | 81.37% | 81.31% | 81.65% | +0.33 (−0.43 to +1.12) |
| Normal with 300 m reserve | 75.39% | 75.68% | 75.96% | +0.28 (−0.58 to +1.08) |
| Stress completion | 26.60% | 26.27% | 27.46% | **+1.19 (+0.34 to +2.06)** |
| Stress with 300 m reserve | 22.08% | 22.09% | 23.10% | **+1.00 (+0.16 to +1.84)** |
| Stress field miss | 6.62% | 7.28% | 6.72% | −0.56 (−1.17 to +0.03) |

Wider training beat extra PPO under stress in all five seeds, which points to the wider conditions
and not the extra updates. In normal weather no difference is clear. [All control intervals](../frontier/control.json).

On alternative stress starts, wider training beat the equal-budget control by
0.86 points (−0.10 to +1.92). At the stronger shift of 1.5 the difference
was +0.52 (−0.17 to +1.17). The separate large-eddy panel gave no clear
advantage either. These comparisons are exploratory and use the original
2022 weather. Use commit `5d89e89` to regenerate them with the locked simulator.

### Completion by forecast condition

Each entry goes from the five original pilots to the five continuations.
The sample counts refer to distinct task seeds. Cloud streets occurred on
only four region-days, so small subgroup differences are exploratory.

| Forecast | Starts | Normal | Stress |
|---|---:|---:|---:|
| Blue | 1,222 | 90.18% → 90.02% | 31.65% → 32.67% |
| Cumulus | 732 | 81.94% → 82.60% | 25.36% → 26.01% |
| Fading | 903 | 78.25% → 80.09% | 32.54% → 33.38% |
| High cloud | 337 | 85.76% → 85.58% | 23.15% → 22.49% |
| Cloud streets | 103 | 62.14% → 60.78% | 11.46% → 13.20% |
| Weak | 465 | 72.60% → 71.10% | 17.03% → 18.97% |
| Windy | 334 | 70.06% → 70.30% | 16.23% → 16.83% |

## Training on 2023–24 weather

We continued each of five frozen World pilots with four recipes for eight PPO
updates each. That is 2,097,152 decisions per continuation and 41,943,040 in
total. The extra PPO control isolates the effect of taking more updates.
All four recipes kept 15% large-eddy training. The students saw the same
215 cockpit inputs in every arm. The controller could still redirect them to
a field. We now count those overrides.

The wider recipe alternated standard, intermediate, full stress and intermediate
simulator settings. Stress changes thermal width and strength, aircraft drag,
sensor noise, weather error and data availability together. It is a sensitivity
test. Its frequency in this study has no interpretation as a real weather probability.
The stress panel uses the same full stress setting that the wider recipe trained on,
with new days and tasks. A gain there shows that the pilot learned those conditions.
It does not show that the pilot copes with other kinds of bad weather.

Eight updates are a short continuation. Each simulated glider started at launch and flew
5,120 s (85 min), while 55% of the original seed 4 pilot's normal finishes in 2022 took longer.
Late decisions and final glides therefore got little practice in every arm. The results below for
extra PPO and the teacher apply to this short recipe, and a longer run could differ.
Teacher guidance added a decaying loss for imitating the privileged pilot's
choice of flight mode and control targets on states the student visited.

## Selecting on 2025 weather

Each comparison used the same 4,096 task seeds across 65 eligible region-days.
Entries below are five-seed means. Reserve requires finishing without dropping
below 300 m. The last two columns are changes from each recipe's own parent
on tasks both finished under normal conditions.

| Recipe | Normal finish | Normal reserve | Stress finish | Stress reserve | Speed Δ (km/h) | Circling Δ (min) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 78.31% | 72.58% | 23.23% | 18.93% | — | — |
| Extra PPO | 78.14% | 72.55% | 23.18% | 18.74% | +0.20 | −0.22 |
| **Wider skies** | **78.38%** | **73.10%** | **23.96%** | **19.51%** | −0.38 | +0.45 |
| Teacher | 76.53% | 69.98% | 20.86% | 16.26% | +1.77 | −2.97 |
| Both | 77.59% | 71.74% | 23.12% | 18.55% | +0.72 | −1.37 |

Wider skies gained 0.73 points in stress completion versus the original
(95% interval −0.03 to +1.47) and 0.79 versus extra PPO (−0.03 to +1.68).
The gain versus the original was positive in all five seeds. It qualified
for confirmation under the [predefined rule](design.md).

The teacher-only arm traded height for pace. It spent about three fewer minutes
circling on common finishes, lost 2.60 points of normal reserve finishes and
lost 2.37 points of stress completion (−3.56 to −1.28). All five seeds lost
completion on both panels. The teacher can see lift the student cannot.
Imitating a fast departure without that information is a plausible explanation.
This study did not isolate departure decisions or test every form of distillation.

![Paired changes in finish rate for four training recipes and the finalist](training.png)

## Altimeter and diversion experiments

These runs always use the original seed 4 weights. Each row uses the same
task seeds. The simulator's field check tests the field ranked first by
estimated arrival height against a distance limit at 200 m above ground.
“Miss” means that field failed this test, expressed as a share of **all**
flights. No approach or touchdown is simulated.

| 2025 configuration | Normal finish | Normal miss | Stress finish | Stress miss | Stress flights overridden |
|---|---:|---:|---:|---:|---:|
| Standard, 800 m margin | 78.69% | 0.39% | 22.36% | 7.74% | 66.87% |
| No automatic diversion | 79.74% | 9.01% | 22.63% | 34.69% | 0.00% |
| 1,550 m margin | 77.10% | 0.05% | 21.61% | 1.22% | 79.88% |
| Simulated ground reference | 78.37% | 0.20% | 22.68% | 3.93% | 70.75% |
| Fixed −40 m | 77.25% | 0.02% | 22.51% | 0.71% | 81.01% |
| Fixed zero | 78.20% | 0.20% | 22.31% | 3.61% | 70.56% |
| Fixed +40 m | 77.71% | 4.98% | 21.31% | 22.83% | 44.58% |
| Fixed +40 m, 1,550 m margin | 77.17% | 0.22% | 21.14% | 3.32% | 74.05% |

Overreading by 40 m reduced diversions and raised the stress miss rate by
19.21 points versus zero bias (+17.49 to +20.98). The shared controller
uses indicated height to decide when to divert. Removing it traded a small
finish gain for substantially more misses. The larger margin helped under
positive bias but lost 1.59 points of normal completion with the usual errors.

The ground reference estimates a static offset at a surveyed field and
leaves 8 m standard deviation of residual error. It cut stress misses by
3.81 points (−4.67 to −2.96) and passed the normal flight tolerances.
This is an extra synthetic measurement. The policy weights were unchanged.

On 2022 stress flights the ground reference reduced original seed 4 misses
from 6.54% to 4.20% (−2.34 points, −3.35 to −1.33). It reduced
wider seed 4 misses from 6.62% to 3.81% (−2.81, −3.82 to −1.81).
For that wider pilot, normal completion fell from 82.13% to 81.32%,
stress completion rose from 26.95% to 27.32% and stress reserve finishes
fell from 22.88% to 22.63%. One training seed and a static bias assumption
are insufficient to make calibration a default.

![Field check sensitivity to fixed and randomly drawn altimeter errors](instruments.png)

### Is the score measuring the right field?

In [16,384 replayed flights](field-audit.csv), every outcome, duration and override
count matched. A nearer field met the cutoff in 21 of the standard pilot's
317 stress misses. Switching the metric to nearest distance would have changed
the standard and calibrated counts from 317 versus 161 to 296 versus 149.
Distance alone ignores the wind-dependent ranking. Neither check establishes
whether a landing was possible. We retained the original definition for scoring.

### One flight where the ground reference cost a finish

An independent demonstration seed, 970000000, drew a weak day in Georgia,
a 91.47 km circuit and an LS4. The standard pilot finished in 77 min 52 s
and stayed above 436 m. The wider pilot finished in 89 min 14 s, reached
a low of 211 m and spent 148 s below 300 m. The calibrated original reached the field cutoff after
16 min 54 s and 17.74 km of task progress. It incurred five overrides.
All three replays match their [recorded flight summaries](demo/cases.json).
Each animation compresses its own flight time.

| Original | Wider training | Original with ground reference |
|---|---|---|
| ![Standard pilot completing the circuit](demo/standard.gif) | ![Wider pilot completing with less reserve](demo/wide.gif) | ![Calibrated pilot reaching the field cutoff](demo/ground.gif) |

## What to do next

1. **Separate the sources of stress.** Vary thermal width, strength, glider
   drag, sensor errors and weather latency individually. Inspect the 391
   gains and 335 losses by first divergence, height band and climb decision.
2. **Improve lift estimates before imitating more actions.** Refit the map
   using corrected, delayed scans. Predict usable climb probabilities with
   uncertainty, then test whether a new student benefits from those estimates.
   Include a no-map control and report calibration by forecast condition.
3. **Reconcile diversion and scoring.** Record both selected and nearest
   fields, then simulate the final approach with wind and terrain. Measure
   how frequently the controller rescues or interrupts a flight. Repeat the
   ground check with time-varying drift, reference errors and multiple seeds.
4. **Use fresh dates and regions.** The 2022 confirmation panel is now spent.
   Keep a new holdout for the next promotion, with more independent windy
   and cloud-street days. Do not remove unsuccessful cases after scoring.

### Published tables

| Stage | All outcomes | Matched tasks | Conditions | Intervals and hashes |
|---|---|---|---|---|
| Validation | [CSV](val-scores.csv) | [CSV](val-paired.csv) | [CSV](val-conditions.csv) | [JSON](val.json) |
| Confirmation | [CSV](confirm-scores.csv) | [CSV](confirm-paired.csv) | [CSV](confirm-conditions.csv) | [JSON](confirm.json) |
