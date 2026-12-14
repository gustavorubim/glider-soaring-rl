# Past pilot decisions and replays

[Current pilots and commands](../../README.md) · [Soaring-day study](../day-study/README.md) · [Full experiment log](../../experiments/EXPERIMENTS.md)

The sections below preserve the conclusions recorded at the time of each experiment. They used different simulator revisions and seed panels.

## Regional benchmarks and training studies

The [forecast-selected benchmark](../altair/README.md#which-tasks-belong-in-the-benchmark)
separates the effect of choosing a day from changing task distance.
On 60 offered dates, the original weather screen accepted 41. A stricter
rule accepted 24 and assigned the same 40–80 km task to every pilot.
Cockpit SAC finished 33/48 starts, keeping 300 m on 21. Autonomous
finished 27/48 and kept reserve on 18. Both earned fewer kilometres
per offered date. Keep the [fixed comparison](../altair/scorecard.png)
alongside the [forecast results](../altair/planning.png). Fading,
legacy and simulator stress tests are scored separately.

The [direct PPO study](../altair/README.md) compares reconstructed
netto, cockpit inputs, three network widths and sensitivity to instrument
and weather changes. The 128-unit student finished 49.2% of the fixed
regional tasks but spent 17.8 extra minutes circling on shared finishes
with Autonomous. None of the seven new policies qualified for promotion.
Explore the [flight replay](../altair/replay.html),
[ground tracks](../altair/flights.png), [robustness chart](../altair/robustness.png)
and [offline reproduction guide](../../experiments/README.md#direct-ppo-and-instrument-robustness).

The [strategic transfer comparison](../stride/README.md) tests mixed
training, predictive thermal cues and pilot-specific preflight planning.
Mixed training finished 50.4% of fresh 60 km draws versus 49.2% for
Strategic PPO. The advantage was uncertain. The more conservative planner
increased finishes for all six pilots, with mixed effects on distance.
See the [interactive flight replay](../stride/replay.html),
[comparison chart](../stride/scorecard.png),
[Autonomous input sensitivity](../stride/README.md#is-autonomous-exploiting-a-shortcut) and
[reproduction steps](../../experiments/README.md#strategic-transfer-and-preflight-risk).

The [Horizon v2 study](../venture/README.md) compares strategic PPO,
recurrent checkpoints, a privileged lift diagnostic and satellite-informed
preflight planning. Strategic PPO finished 56.1% of the fixed 60 km tasks
versus 48.8% for Autonomous. Its advantage was uncertain and it lost
ground on legacy tasks. Both packaged pilots remain unchanged.
Explore the [paired replay](../venture/replay.html), [scorecard](../venture/scorecard.png)
and [offline preflight map](../venture/preflight.html).

The [regional preflight study](../horizon/README.md) includes an
[offline weather viewer](../horizon/preflight.html), [paired tracks](../horizon/flights.png)
and a [three-seed recurrent PPO comparison](../horizon/scorecard.png).
Quadrupling the training budget reduced completion on new 60 km tasks.
The regional planner increased completed kilometres for autonomous at
the cost of fewer reserve finishes. Both packaged pilots remain unchanged.

The [seasonal Florida benchmark](../season/README.md) separates forecast-selected
tasks from challenge, stress and legacy tests. On a fixed 60 km task, autonomous
finished 21 of 35 accepted dates and 2 of 25 declined dates. Cockpit finished
19 and 4, respectively. Asking for 83 km on average on those accepted dates
reduced both completion and credited distance for both pilots. See the
[scorecard](../season/scorecard.png), [flight paths](../season/flights.png)
and [offline reproduction steps](../../experiments/README.md#seasonal-forecast-benchmark).

## Predictive training study

The [training comparison](../predictive/README.md) tests MacCready speed
pretraining and forecasting future climb, energy and reserve. The combined
pilot cut time on shared finishes by 5.6% and lost 7.2 percentage points of
reserve finishes. The autonomous baseline remains the default.

[Compare five pilots locally](../predictive/replay.html) ·
[198.6 km task](../predictive/shared.gif) ·
[Sparse lift](../predictive/shifted.gif)

## Flight computer study

The [cockpit comparison](../cockpit-study/README.md) tests MacCready,
thermal centering, a horizontal wind EKF and an eight-scenario speed solver.
The autonomous pilot remains the default. Restoring the simulated cloud image
helped much more than adding speed calculations. [Compare four pilots on the
same two tasks](../cockpit-study/replay.html) by opening the HTML locally,
or [watch the shifted-weather flight](../cockpit-study/shifted.gif).

The [Florida archive](../flight-archive/README.md) and [weather-conditioned
simulator](../realism/README.md) measure how far the simulated flights
still differ from contest tracks.

## Counterfactual thermal decisions

In the [counterfactual flight study](../fork-flights/README.md), changing a single
thermal decision changed whether the glider finished in 20 of 41 matched encounters.
None of the 12 fine-tuned pilots matched the existing autonomous pilot's 64 finishes
on 120 held-out courses. The packaged pilot remains the default.

[Five futures](../fork-flights/fork.gif) · [Shared finish](../fork-flights/shared.gif) ·
[Shifted weather](../fork-flights/split.gif) · [Scorecard](../fork-flights/scores.png)

## Curriculum and rewards

The [curriculum and reward study](../reserve-study/README.md) trained 18 continuations.
Combining a weak-turn cost with a height buffer improved completion on the first test,
but the gain did not repeat on 120 fresh courses. The autonomous baseline remains unchanged.

[Scorecard](../reserve-study/scores.png) · [Weak lift](../reserve-study/weak.gif) ·
[Height buffer](../reserve-study/reserve.gif) · [Both rewards](../reserve-study/joint.gif)

## Thermal skills study

The autonomous baseline finished **61 of 120** fresh tasks, including 57 with at least
300 m of height throughout. Five continuations trained with three seeds each. None
improved both outcomes on average. The departure pilot averaged 3.3 fewer minutes
circling on shared finishes, but its mean finish count fell to 59.

[Six pilots on the same circuit](../thermal-skills/shifted-routes.png) ·
[Synchronized replay](../thermal-skills/shifted-comparison.gif) ·
[Seed comparison, methods and decision](../thermal-skills/README.md)

## Original autonomous qualification

In the earlier test on a different set of launches, the pilot also finished **61 of 120** courses. It started from the unassisted
eight-frame weights and trained for 1,507,328 additional simulator steps. The basic cockpit
and cloud inputs won validation. Its optional thermal, filtering, energy and performance
calculations are disabled.

| Pilot | Changing weather | Shifted weather | Finished | Stayed ≥300 m throughout and finished |
|---|---:|---:|---:|---:|
| **Autonomous PPO** | **45/60** | **16/60** | **61/120** | **51/120** |
| Parent with the same sensors | 44/60 | 13/60 | 57/120 | 54/120 |
| Original unassisted | 40/60 | 15/60 | 55/120 | 48/120 |
| Completion with route guidance | 40/60 | 15/60 | 55/120 | 48/120 |
| Hybrid + Route | 49/60 | 24/60 | 73/120 | 67/120 |

The new pilot averaged 9.7 minutes faster on the 50 tasks it and its sensor-matched parent
both finished. Its four extra finishes came with three fewer reserve finishes. The 95% paired
interval for the completion difference spans −3.3 to +10.0 percentage points. With one training
seed per recipe, the results support further testing. The autonomous model is the new research baseline. The original benchmark keeps its historical profile names, including `baseline` for the older capped model.

[Selection, matched flights and all 2,338 catalogue starts](../full-pilot/README.md)

## Earlier completion benchmark

**Comparison with the previous simulator.** PR 18 published **241/360** core finishes for these same
weights and guidance. The release measured **14 fewer**. Replaying PR 18 on macOS produced
248/360 physically valid finishes, versus 227/360 on the corrected aircraft. Across identical
starts, the release gained 35 finishes and lost 56. The full scorecard also measures the effect of route guidance on this aircraft.
[Same-machine comparison and changed flights](../benchmark/latest/README.md#why-the-previous-release-scored-higher)

The assisted pilot finished **227/360 core tasks (63.1%)**. On **205** of those flights
it stayed at or above 300 m AGL from launch to finish. The other 133 starts ended in
133 landouts and 0 timeouts. In shifted skies it completed
**95/210** tasks, including 88 above the reserve throughout. On its completed core flights,
median cross-country speed was **39.6 km/h**, median elapsed time was 153 minutes and
the median fraction of the flight spent circling was 27%.

| Benchmark panel | Tasks finished by the completion pilot |
|---|---:|
| Core | 227/360 |
| Stress | 15/150 |
| Shifted skies | 95/210 |
| Familiar families | 749/1,248 |
| Measured wind | 12/57 |

Strong wind and sparse lift still cause frequent landouts. [Full scorecard, failure breakdowns and per-flight data](../benchmark/latest/README.md)
