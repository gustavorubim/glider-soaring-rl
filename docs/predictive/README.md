# Can an autonomous glider learn when to use MacCready?

**Keep the packaged autonomous pilot.** MacCready pretraining produced
a measurable response to the setting. The validation winner combined
that pretraining with prediction. It flew faster on shared finishes and
lost too many finishes with reserve. Prediction alone merits another
trial under better reserve training. It had the lowest test cost, although
the uncertainty interval includes no improvement.

[Open the interactive replay locally](replay.html) · [Scoring protocol](protocol.md) ·
[Promotion decision](decision.json) · [Full data](test.csv)

## Watch the pilots

Select any two of the five pilots in the [standalone HTML comparison](replay.html).
The panels share a clock and scales. Scrub through each leg to compare
airspeed, altitude, calculated speed, available MC and remaining distance.
The ten replays match their original scored records, including the physical
outcome. All commands were also checked against the deterministic policy.
The two course choices illustrate outcomes and do not estimate their frequency.

| Test case | What to watch |
|---|---|
| [198.6 km, changing weather](shared.gif) · [still](shared.png) · [data](shared.json) | The combined pilot finished in 3:46:51 versus 4:04:18 for the baseline. It spent 7:33 less circling and dipped to 481 m versus 604 m. Solver alone and prediction alone landed out early. |
| [56.3 km, sparse lift](shifted.gif) · [still](shifted.png) · [data](shifted.json) | Both pilots with solver pretraining landed out on the last leg. Prediction finished in 56:26 and never went below 571 m. Cockpit PPO finished sooner but dipped to 221 m. The baseline finished in 1:09:59. |

Case 198160005 is closest to the median combined/baseline elapsed time ratio
among their shared finishes. Case 199120017 is closest to the median length
among shifted tasks where their outcomes differed. These choices use the
individual checkpoints fixed by validation.

![Five autonomous pilots on the same sparse-lift task](shifted.gif)

## Qualification

We used independent sets of 36 validation courses and 120 test courses, with
the original model and all twelve continuations flying every course. We
verified identical task and weather fingerprints for each launch. Each panel
covered six families. Weather changed during all flights. The shifted panel
also changed the weather distribution. The baseline is evaluated once per
course. The other rows pool three training seeds on those same courses.

![Results by method with seed variation and common finishes](comparison.png)

| Pilot | Starts | Finished | Reserve | Landouts | Timeouts | Deadline cost ↓ | Cruise TAS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Autonomous baseline | 120 | 69 | 67 | 51 | 0 | 0.7419 | 27.29 m/s |
| Cockpit PPO | 360 | 196 | 174 | 164 | 0 | 0.7423 | 27.44 m/s |
| Solver pretraining | 360 | 193 | 169 | 167 | 0 | 0.7466 | 28.81 m/s |
| Prediction | 360 | 200 | 182 | 160 | 0 | 0.7320 | 27.31 m/s |
| Combined | 360 | 193 | 175 | 167 | 0 | 0.7443 | 28.71 m/s |

A reserve finish stays at or above 300 m for the whole flight. A failure
costs one. A finish costs elapsed time divided by deadline. Cruise TAS is
time-weighted over samples with absolute bank below 0.175 radians. The
paired efficiency file also reports speed differences on shared finishes.
Caution applies to every elapsed time comparison because failed flights
are excluded. This study used new starts, so the baseline counts differ
from the [earlier cockpit study](../cockpit-study/README.md).

**Locked decision.** Validation chose combined with mean cost 0.7581.
Its middle validation seed 195110000 finished 64/120 with 59 reserve,
compared with 69 and 67 for the frozen reference. Only four of twelve
criteria passed. On the 163 common finishes across the three seeds, the
combined policy took 5.60% less time (95% interval 1.29% to 9.93% less)
and circled 1.57 minutes less (4.24 less to 1.10 more). Its average
paired cruise airspeed gain was 1.41 m/s. Across all starts the completion
difference was −3.89 percentage points (−10.56 to +3.06) and reserve
difference was −7.22 points (−14.17 to −0.28). On shifted courses,
reserve finishes fell from 21/60 to an average 15.3/60.

**Prediction alone.** On 173 shared finishes with the baseline, time fell
5.79% and circling fell 3.81 minutes. The mean paired cruise airspeed
difference was just +0.05 m/s. Minimum altitude was about 48 m lower on
those paired flights. Against the matched cockpit PPO control the time
gain shrank to 0.23% and the cost difference was −0.0102
(−0.0374 to +0.0170). The data cannot reliably attribute a speed advantage
to the prediction loss itself. Its best individual seed had 70 finishes
but only 64 with reserve. Choosing it after viewing test outcomes would
invalidate the selection rule.

Intervals use 6,000 crossed bootstrap draws over training seeds and courses,
stratified by weather and task family. Three seeds leave substantial
uncertainty. Intervals for individual contrasts are exploratory.

[Validation](validation.csv) · [Test by seed](per-seed.csv) ·
[Weather panels](panels.csv) · [Task families](conditions.csv) ·
[Paired intervals](pairs.csv) · [Cruise and circling](efficiency.csv)

## What changed in training

This is a two-by-two experiment. Every new pilot used the full
[clocked cockpit](../cockpit-study/instruments.md) and the same synthetic
cloud cues, aircraft, PPO reward and eight-frame history. Each started
from the same packaged autonomous network with zero weights on new
features. All decisions came from the learned bank and speed outputs.
The filter and stochastic speed optimizer remain available separately.
This screen uses the deterministic MacCready calculator and the same
simple wind fusion as the previous full cockpit.

| Method | Before PPO | Between PPO updates |
|---|---|---|
| Cockpit PPO | Parent initialization | Fit a diagnostic head with the actor frozen |
| Solver pretraining | Imitate a blended speed target | Fit a diagnostic head with the actor frozen |
| Prediction | Parent initialization | Train the actor and head on four outcomes |
| Combined | Imitate a blended speed target | Train the actor and head on four outcomes |

The parent flew 72 independent teaching tasks, providing 75,624 snapshots
sampled every five seconds. At 25,366 eligible snapshots, the speed label
was halfway between the parent's bounded command and the displayed
speed-to-fly. Eligibility required a started task, valid instruments and
ground track, less than 10° bank and indicated altitude at least 600 m.
Other speed labels and all bank labels retained the parent's command.
Solver arms used three imitation passes with fourfold weight on bank error.
The ordinary PPO and prediction arms skipped imitation.

Each method then trained with seeds 195110000, 195120000 and 195130000
for 262,144 PPO transitions per seed. We froze all 12 resulting models
before validation. There were 3,145,728 new PPO transitions plus the
separate teacher archive. The original packaged pilot was frozen throughout.
The small networks used parallel CPU simulation with a single Torch
thread per worker. The GPU handled batched diagnostic inference.

**Auxiliary learning.** A four-output linear head reads the final actor
representation. After each PPO update, the head trains on 20 batches of
256 samples from completed teaching flights. Only the prediction and
combined methods allow this gradient to change the actor. A penalty on
changes to the current policy's action means limits disruption. The
prediction heads are saved separately and have no role in choosing
commands during flight.

Labels come from future indicated height and airspeed, computed offline
after a teaching flight ends. The pilot never receives the future readings.
The labels describe outcomes along the parent pilot's chosen path. They
cannot establish what would happen on a different course.

[Training code](../../experiments/predict_train.py) ·
[Trajectory labels](../../experiments/predict_data.py) ·
[Data splits and flight fingerprints](data.json) · [Weights and seeds](training.csv)

## Did the pilots use MacCready?

![Command changes at different heights and bank angles](response.png)

We replayed 24 held-out parent flights twice through the instrument pipeline,
with manual MC fixed at 0 and at 3 m/s. All 27,334 original observations
matched the regenerated histories. The test changed the setting and
dependent calculations, keeping the path and measurements fixed. On the
9,211 frames meeting the teaching criteria, the calculated target rose
9.39 m/s. These are repeated observations within 24 flights.

| Method | Mean signed speed change | Mean absolute change | Fraction requesting more speed |
|---|---:|---:|---:|
| Cockpit PPO | +0.023 m/s | 0.053 m/s | 43.9% |
| Solver pretraining | +1.465 m/s | 1.465 m/s | 87.0% |
| Prediction | +0.017 m/s | 0.053 m/s | 40.4% |
| Combined | +1.507 m/s | 1.507 m/s | 87.4% |

The combined response ranged from +1.48 to +1.55 m/s across seeds.
A follow-up check found +0.92 m/s in 1,310 straight-flight samples below
600 m and +0.029 m/s in 10,961 samples with at least 20° bank. A learned
response can carry over to altitudes outside the supervised regime. The
mean absolute change fell to zero on the 158 unavailable-setting samples
for which all eight input frames were identical. A model can still remember
an earlier reading when just the newest setting expires.

[All response measurements](sensitivity.csv) · [By flight regime](context.csv)

## Can the pilot anticipate lift?

The primary forecast event was a 20-second average gain of at least 1 m/s
in total energy height anywhere in the next 120 seconds. The head also
predicted the best 20-second gain rate, the net 120-second energy change
per second, and reaching the next point without indicated height falling
below 300 m. The waypoint label ends on a target change or the last
preterminal observation. It is a proxy. The promotion metric uses the
complete physical flight including terminal altitude.

We scored 26,758 complete two-minute horizons and 27,334 waypoint labels.
Brier score is the mean squared error of an event probability. MAE is
mean absolute error. Lower is better throughout.

| Head | Lift Brier | Best climb MAE (m/s) | Energy MAE (m/s) | Next-point reserve Brier |
|---|---:|---:|---:|---:|
| Training average | 0.2102 | 0.737 | 0.720 | 0.1632 |
| Cockpit PPO | 0.1248 | 0.433 | 0.354 | 0.0933 |
| Solver pretraining | 0.1244 | 0.431 | 0.351 | 0.0930 |
| Prediction | 0.1202 | 0.427 | 0.349 | 0.0942 |
| Combined | 0.1203 | 0.427 | 0.348 | 0.0942 |

**Exploratory split.** An aggregate improvement can mostly reflect useful
lift already being exploited. We separated samples with eight consecutive
valid readings after task start. Quiet cruise required less than 10° bank
and netto at most 0.35 m/s throughout. Turning required at least 20° bank.
The table compares the combined head with its solver-only counterpart.
Intervals resample entire courses and training seeds in 6,000 paired draws.

| History | Frames | Flights | Event rate | Combined Brier | Change and 95% interval |
|---|---:|---:|---:|---:|---:|
| Quiet cruise | 2,316 | 24 | 13.2% | 0.11393 | −0.00052 [−0.00200, +0.00072] |
| Sustained turn | 5,046 | 21 | 72.1% | 0.09305 | −0.00593 [−0.00770, −0.00409] |

The simple teaching-set event frequency for quiet cruise scored 0.11453.
The combined pilot barely improved on it. The prediction-only comparison
showed the same pattern. The evidence for useful forecasting is strongest
during existing turns. This experiment does not establish an ability to
locate unseen thermals.

[Prediction errors](predictions.csv) · [Regime scores](acquisition.csv) ·
[Paired differences](acquisition-pairs.csv)

## Stress and historical weather

The four locked cockpit representatives each flew twelve additional tasks
under four MC conditions. Cells give finishes / reserve finishes out of
twelve. All remaining starts were landouts.

| Method | Usual schedule | Fixed zero | Fixed 3 m/s | Missing |
|---|---:|---:|---:|---:|
| Cockpit PPO | 7 / 7 | 8 / 8 | 8 / 8 | 7 / 7 |
| Solver pretraining | 8 / 6 | 6 / 6 | 6 / 5 | 8 / 7 |
| Prediction | 5 / 4 | 8 / 8 | 8 / 7 | 5 / 4 |
| Combined | 6 / 6 | 8 / 6 | 7 / 5 | 9 / 9 |

The combined pilot did best with the setting missing on this small panel.
That result argues for testing the information value of the setting.
A higher MC was assigned independently of true future lift during manual
operation. Learning sensitivity to such a setting does not make it reliable.
Do not infer a preferred MC from these twelve simulations.
[Stress flights](stress.csv) · [Summary](stress-summary.csv)

The [opt-in atmosphere](../realism/README.md) used the same two archived
Florida forecast backgrounds as the previous study, with 12 new task seeds
per day. Each simulated triangle had three 25 km legs. The baseline finished
8/24 with five reserve, cockpit PPO 9/24 with six, solver 7/24 with three,
prediction 8/24 with five, and combined 9/24 with four. The other flights
landed out. Two dates cannot establish generalization. The historical
contest records were used only for the prior simulator calibration.
[Transfer flights](transfer.csv) · [By day](transfer-summary.csv)

## Recommendation

1. Retain prediction as a research objective. In the next trial, compare
   it with matched cockpit PPO on new seeds. Track energy lost from a
   thermal exit to the next usable climb and measure reserve risk on
   repeated departures from the same simulated states.
2. Give the solver information value. Sample estimates of the next climb
   from past readings and time-available weather, then randomly corrupt
   or hide them. Compare those against shuffled estimates. Train the
   policy to distinguish a useful estimate from an unreliable one and
   explicitly test low-altitude behavior.
3. Test quiet-cruise acquisition using delayed cloud cues and entire held-out
   weather days. Use the rate for that flight regime as a reference.
   A strategic routing trial should measure whether alternative routes
   actually change the chance of finding lift.

## Reproduce the study

Run from the repository root in the development environment. Worker counts
can be reduced. Keep raw traces and weights under the ignored
`experiments/results/predictive/` tree. Reuse caches only with unchanged
sources and inputs. The desktop replay and data tables are standalone.

```sh
uv sync --dev
python experiments/predict_data.py --workers 18
python experiments/predict_train.py --workers 12
python experiments/predict_probe.py --histories --workers 7
python experiments/predict_probe.py
python experiments/predict_context.py
python experiments/predict_acquisition.py
python experiments/predict_eval.py --workers 20
python experiments/predict_transfer.py --workers 4
python experiments/predict_report.py
python experiments/predict_charts.py
python experiments/predict_replay.py --replay
python experiments/predict_report.py
python -m pytest -q
ruff check .
```

[Protocol](protocol.md) · [Selection](selection.json) · [Decision](decision.json) ·
[Source and artifact hashes](manifest.json) · [Experiment log](../../experiments/EXPERIMENTS.md)

The manifest records working-tree bytes on Windows. Line-ending conversions
can change checksums on other checkouts. These are simulator experiments.
They do not validate operational instruments, safe speeds or pilot advice.
