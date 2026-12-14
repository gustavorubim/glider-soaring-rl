# Strategic PPO · Transfer, thermal choice and preflight risk

[Flight replay](replay.html) · [Scorecard](scorecard.png) · [Per-seed results](paired.csv) · [Frozen protocol](protocol.md) · [Offline repeat](../../experiments/README.md#strategic-transfer-and-preflight-risk)

## Pilot decision

**Keep Autonomous as the default, Cockpit as the opt-in package and
Strategic PPO as the research control.** Mixed is worth retesting.
None of the three new pilots met the [frozen promotion rules](gates.csv).

![Completion by weather panel and completed distance by planning rule](scorecard.png)

### Primary flights at fixed 60 km

| Pilot | Finishes | Rate | Kept 300 m | Floor exits | Timeouts | Speed vs Autonomous |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous | 36/82 | 43.9% | 24 | 46 | 0 | Reference |
| Cockpit | 40/82 | 48.8% | 24 | 42 | 0 | −0.16 km/h |
| Strategic PPO | 121/246 | 49.2% | 72 | 125 | 0 | +1.30 km/h |
| Mixed | **124/246** | **50.4%** | **77** | 122 | 0 | +1.50 km/h |
| Predictive | 111/246 | 45.1% | 72 | 135 | 0 | +0.52 km/h |
| Combined | 103/246 | 41.9% | 75 | 143 | 0 | +0.69 km/h |

Every pilot saw the same 82 scenarios. The four strategic rows use all
three training seeds. Strategic PPO finished 43, 42 and 36 flights in
seed order. Mixed finished 40, 42 and 42. The 1.2 percentage point gain
has a [paired 95% interval](intervals.csv) of −5.7 to +8.1. The apparent
gain came from one seed. Strategic previously finished 56.1% on different
simulator draws. Comparing the candidates with that number would change
the question.

Mixed [recovered 37 flights and lost 34](versus-strategic.csv) versus
Strategic on matching training and simulator seeds. It gained an average
0.70 km/h among common finishes, but two of three seeds were slower.
Mixed spent 19.0% of flight time circling versus 17.9% for Strategic.

Across the two training mixtures, adding the thermal estimates reduced
completion by 6.3 points on average (95% date interval −10.8 to −1.8).
On seasonal training alone the change was −4.1 points. On mixed training
it was −8.5 points. This tests the additional inputs and retrained network
together. It cannot distinguish a poor thermal estimate from a policy
that struggles to use it.

### Transfer and fading lift

Each cell gives finishes / finishes keeping 300 m. All other attempts
ended at the simulator floor. There were no timeouts.

| Pilot | Confirmation | Legacy | Fading | Starts per column |
|---|---:|---:|---:|---|
| Autonomous | 3 / 2 | 13 / 13 | 0 / 0 | 6, 24, 22 |
| Cockpit | 4 / 2 | 12 / 10 | 0 / 0 | 6, 24, 22 |
| Strategic PPO | 9 / 7 | 35 / 34 | 4 / 2 | 18, 72, 66 |
| Mixed | 10 / 7 | 38 / 35 | 3 / 0 | 18, 72, 66 |
| Predictive | 11 / 7 | 31 / 29 | 1 / 1 | 18, 72, 66 |
| Combined | 12 / 9 | 31 / 29 | 1 / 1 | 18, 72, 66 |

Mixed closed much of the legacy gap in raw completion. It still fell
short of Autonomous on both rates and all three fading finishes dipped
below reserve. Combined did well on six confirmation scenarios and lost
the most primary tasks. The primary panel carries substantially more
information about regional performance.

[![Scored paths and altitude histories](flights.png)](replay.html)

Open the [replay](replay.html) locally. On February 6 the predictive
pilot finished with a 375 m minimum while Strategic hit the floor. On
April 23 Strategic finished and Predictive hit the floor. Use the slider
to compare where they separate. The third case shows a mixed-training
win on a legacy task. In the last case Strategic catches another climb
but still runs out of height. The [examples](examples.json) use seed
381000000 for every PPO recipe and favor disagreements, with dispersion
then simulator seed as tie-breakers. They illustrate behavior rather than
its frequency.

## Planner decision

**Keep the 60 km benchmark. Retain risk-aware planning for experiments
with Mixed.** The new rule improved completion and reserve rates against
fixed 60 km for all six pilots. It did not beat both alternatives on
distance for any of the three reference pilots. The [planner checks](planner-gates.csv)
therefore reject general promotion.

| Pilot | Fixed km/offer | Horizon v2 km/offer | Risk-aware km/offer | Risk-aware finishes | With reserve | Floor exits |
|---|---:|---:|---:|---:|---:|---:|
| Autonomous | 18.00 | 22.83 | 16.67 | 41/82 | 25 | 41 |
| Cockpit | 20.00 | 22.50 | 22.17 | 45/82 | 29 | 37 |
| Strategic PPO | 20.17 | 23.94 | 19.56 | 138/246 | 82 | 108 |
| Mixed | 20.67 | 19.67 | 22.56 | 133/246 | 82 | 113 |
| Predictive | 18.50 | 22.00 | 19.22 | 132/246 | 80 | 114 |
| Combined | 17.17 | 20.00 | 20.78 | 130/246 | 87 | 116 |

No timeouts occurred. The [complete planner table](planners.csv) includes
mean declared distance. Strategic PPO averaged just 50.2 km per launch
with the risk rule. Nine of its 41 declarations fell back to 40 km
because nothing met the thresholds. Its 56.1% completion here is on
variable distances. It should not be compared directly with fixed-task
performance as a measure of flying ability.

Mixed and Combined both passed the criteria within their own rows. For
Mixed the gain over fixed was 1.89 km per offer with a [95% date interval](distance-intervals.csv)
from −1.39 to +5.17. The risk-aware model overpredicted mean completion
for all six pilots. Treat the thresholds as experimental preferences.
The most useful next check is a new season with independently calibrated
forecast errors and a different weather generator.

## Is Autonomous exploiting a shortcut?

In a follow-up after scoring, we held the policy and all 82 primary
scenarios fixed and changed one input group at a time. This adds 492
diagnostic flights. They do not enter any promotion decision.

![Autonomous input sensitivity](instruments.png)

**The strongest dependence was on vario feedback.** With both channels
set to zero, circling fell from 17.8% of flight time to 0.55% and all
82 flights reached the floor. Hiding gross climb alone left 29 finishes.
Hiding netto alone left 19. Reconstructing netto by adding nominal sink
at indicated speed, bank and altitude to measured gross climb restored
34 finishes and 17.7% circling, versus 36 finishes normally. It also
lost three reserve finishes. The paired completion interval for the
replacement is wide (−14.6 to +9.8 points). This is encouraging evidence
for the replacement, not a demonstration of equivalence.

Zeroing the 49 cloud cells gave 40 finishes but one fewer reserve finish.
The 95% interval for the completion difference spans −6.1 to +15.9 points.
Repeating the current frame over the available history gave 32 finishes.
The [masked runs](probe.csv), [single-channel runs](vario.csv) and
[paired estimates](sensitivity.csv) measure sensitivity without retraining.
Setting a channel to zero can itself put the network outside its training
distribution.

### What the pilot actually sees

- The [input adapter](../../experiments/pilot_panel.py) discards unrestricted
  simulator observations. It passes 14 navigation, motion and instrument
  values plus 49 coarse, noisy cloud cells per second. The optional 25
  calculated channels stay zero. Eight frames give 504 active input
  positions in a 704-position vector. The [checkpoint](../../models/autonomous_pilot/README.md)
  inherited a trained parent and received 1,507,328 more training steps.
- Autonomous uses 493,317 parameters across its PPO policy and value
  networks. Strategic adds a 23,559-parameter manager with 116 inputs
  every 32 seconds. Predictive and Combined use 128 inputs and 25,095
  parameters for that manager. Cockpit adds a 59,272-parameter SAC
  module with 116 inputs every four seconds. These are full saved policy
  module counts. The frozen motor still runs for every pilot.
- No future core map or reward enters Autonomous's action function.
  The [physical audit](../../experiments/overnight/audit.py) tracks ordered
  waypoints, floor exits and elapsed time separately from the reward.
  The [simulator](../../soaring_rl/envs/soaring_env.py) generates netto
  by filtering local vertical air motion and adding noise. That signal
  can be cleaner than a reconstruction from imperfect cockpit sensors.
  The [cloud model](../../soaring_rl/envs/realism.py) deliberately creates
  noisy, delayed markers and decoys from the same atmosphere.

The checks did not reveal privileged input leakage or a scoring exploit.
They cannot rule out learned dependence on simplified sensor dynamics.
The next useful test is to retrain with the reconstructed netto channel
and independently vary polar errors, sensor lag and cloud reliability.

## Study design

### Comparing the pilots

Keep the eight-frame Autonomous motor frozen. Cockpit adds a
balanced-replay SAC adjustment every four seconds. The four strategic
recipes all use a PPO manager that changes heading preference, cloud
gain and speed bias every 32 seconds. All motors update at 1 Hz.
No privileged information enters the policies.

| PPO recipe | Training environments | Added observations |
|---|---|---|
| Strategic | Seasonal | None |
| Mixed | Seasonal, regional and legacy | None |
| Predictive | Seasonal | Twelve thermal estimates |
| Combined | Seasonal, regional and legacy | Twelve thermal estimates |

The [training record](training.json) includes three original checkpoints
verified against the prior study and nine new ones. Use the same three
training seeds, 16,384 decisions and 256 PPO updates per recipe and seed.
The training objective and action space stay fixed. Use every final
checkpoint. There is no selection by test score.

The seasonal sampler draws six regular, three challenge and one stress
start per ten launches. Mixed training replaces six positions per block
with three regional and three legacy launches. The regional draws use
2023 weather with 40, 60 or 80 km declarations. The legacy draws sample
six task families under changing or shifted skies. The flight lengths
vary, so equal decision budgets produce different episode counts.

### Predictive thermal cues

At each decision, rank visible cells ahead of the glider in three sectors
using only the noisy cockpit cloud grid, sensed airspeed, altitude, heading,
wind, task geometry and nominal polar. Estimate the intercept with a cloud
moving at 70% of the measured wind. Reject weak cues, infeasible intercepts,
arrivals below the simulated floor and targets more than seven minutes away.
For each sector, return the leading candidate's estimated net height value,
intercept time, margin over 300 m and estimated lift. Empty sectors return
zeros. PPO chooses how to use these inputs.

This is a transparent scoring heuristic. The estimate assumes a two-minute
climb, discounts cloud strength to 65%, applies a ten-minute decay timescale
and charges for detour and reserve loss. The constants were fixed before
scoring. The model has no knowledge of actual thermal positions or future
weather. Only whole-policy flight outcomes are evaluated here. Isolating
prediction accuracy would require an independent target-level study.

### Paired panels

- **Primary** uses the archived 2025 Florida weather dates from
  [Horizon v2](../venture/README.md) and two new simulator seeds on each
  of the 41 accepted dates. The task is always 60 km.
- **Confirmation** uses six 2024 dates and one fresh draw each.
- **Fading** repeats the first accepted date in each month with a launch,
  keeping both simulator seeds and reducing lift to 20% by minute 34.
  All 22 tasks remain 60 km.
- **Legacy** uses 24 fresh starts across six task families and two
  weather generators. All four evaluation panels include every training seed.

Each reference comparison uses matching courses and simulated skies.
A reserve finish requires staying at or above 300 m for the entire flight.
A floor exit ends the simulation. It does not simulate an actual landing.
Paired speed is the mean difference in course speed among common finishes,
averaged across training seeds. Seed and simulator replicas are averaged
within date before 10,000 paired date resamples. The intervals describe
date variation conditional on these fitted weights. They do not cover
all training variability or adjust for multiple comparisons.

### Distance selection

The [six fitted models](planner.json) each use 105 simulated flights from
35 development dates in 2023. The same weather draw is flown at all three
distances. Rotate the PPO training seed by date. Fit completion and reserve
conditional on completion with regularized logistic regression. Multiply
the two probabilities for the joint reserve estimate. The pilots trained
with regional data also used these 2023 dates in training. Evaluation
dates and physics seeds are separate.

Each of 100 bootstrap fits resamples development dates. Perturb the early
Horizon v2 convective potential with one correlated Gaussian shift per
fit, scaled by its hourly validation errors. The uncertainty assumption is
illustrative. All alternatives on a date share that shift. The planner
sees no verification grid or test outcomes.

Among 40, 60 and 80 km routes fitting the forecast time window at 38 km/h,
maximize expected completed kilometres subject to lower 20th percentile
completion and reserve estimates of at least 50% and 35%. If none qualify,
use 40 km and record the exception. These thresholds are research choices.
[Options](options.csv) and [declarations](declarations.csv) precede scoring.
[Calibration](calibration.csv) compares predictions and observations.

The fixed 60 km and original Horizon v2 controls use the same launch screen.
V2 can declare up to 100 km. Reuse each identical flight across planners.
Count only completed declared kilometres, average over simulator draws
and training seeds, then include all 60 dates. The 19 declined dates earn
zero credit. Neither the launch screen nor a decision to stay home was
optimized here.

### Scope

These are new draws on previously studied weather dates. The archive
covers one region and the simulated atmosphere uses a later model cycle
and synthetic thermal fields. The cockpit estimates, reserve criterion
and planning thresholds are for simulator research only. Results do not
establish actual flight safety, forecast accuracy or transfer to new regions.

[Commands and seeds](../../experiments/EXPERIMENTS.md) · [File hashes](manifest.json)
