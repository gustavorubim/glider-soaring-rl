# Glider Soaring RL

[![CI](https://github.com/gustavorubim/glider-soaring-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/gustavorubim/glider-soaring-rl/actions/workflows/tests.yml)

A learned pilot flies a simulated glider cross-country using only what a real pilot could have: cockpit
instruments and delayed weather data. It is never told where the lift is. This is simulator research and
does not provide real-flight guidance.

**Locked cockpit pilot · December 20, 2026.** [Core and its two estimators](models/world/core-lock.json)
remain the default in [world_pilot.py](experiments/world_pilot.py). The package now separates
GPS navigation from physical scoring and clears the thermal finder's history on launch.
[Decision and validation limits](docs/world/december/README.md) · [Offline weather replay](docs/world/december/forecast-replay.html)

![Learned pilot on a normal cumulus day](docs/media/world/cumulus.gif)

On a locked test of 4,096 tasks over 75 days in 2026, it finished **74.0%**, against **61.5%** for a tuned conventional
pilot with the same inputs. It was ahead in all seven flying conditions and 15% faster on tasks both finished. It
missed our targets of 80% finished and 75% never below 300 m, and it does badly in an
altered simulator with much rougher air and weaker, narrower thermals. [Results, more flights and limits](docs/world/README.md).

**Use for new experiments** · [core.pt](models/world/core.pt), which adds a small network that
[finds the centre of the thermal](docs/world/sensing/README.md) from the glider's own instruments. On sealed 2022 days in six new states its recipe finished
77.5% of normal tasks, against 75.0% for the previous default, [wide.pt](models/world/wide.pt), and 58.4% for the conventional pilot. In 2.5 times the turbulence it
finished 60.0%, against 49.3% and 39.1%. It flies 1.3 km/h slower than `wide.pt` in normal air.

![Tasks finished on the sealed 2022 days](docs/world/sensing/sealed.png)

**With a simulated cloud camera** · Use `--pilot predict` to compare seven possible tracks using estimated lift at arrival.
On independent 2020 dates, this [lift forecast](docs/world/visual/README.md) improved completion by 1.45 percentage points
over Core and 0.68 over the [fixed camera rule](docs/world/thermal/README.md), averaging normal and moderately rough air.
All three used the corrected variometer. Core remains the default. [Watch two paired flights](docs/world/visual/README.md#what-changed-in-flight).

In the [camera reliability and route ranking study](docs/world/routes/README.md), Predictive gained
1.57 points over Core with the standard simulated camera on 2019 days. Mixed errors erased that gain.
Learning to rank routes with PPO was inconclusive against Predictive. [Compare the tracks](docs/world/routes/demo/paths.png).

The [follow-up study](docs/world/trust/README.md) tested declining uncertain detours, checking lift
predictions in flight and planning for weak lift. None clearly improved on Predictive across five
training seeds. [Compare all five flight paths](docs/world/trust/demo/paths.png).

[no-map.pt](models/world/no-map.pt) is a lighter version
that needs no satellite pictures. It finishes about as many normal tasks as `wide.pt` and does better in very rough air, but worse in
detailed flow simulations. [Study, limits and side-by-side replays](docs/world/frontier/README.md).

The 2026 results and flights here refer to the original pilot and simulator.

![Tasks finished on the locked 2026 test](docs/world/benchmark.png)

| Pilot | What it sees | Status |
|---|---|---|
| [`world`](models/world/) | Instruments, own climbs and forecast, with an optional lift map from delayed imagery. One plan every 10 seconds | **`core.pt` for new work** · `wide.pt` as the training start · `no-map.pt` without imagery · `pilot.pt` for the original comparison |
| [`autonomous`](models/autonomous_pilot/) | Simulated instruments plus a 7 × 7 cloud map drawn from the true lift, at 1 Hz | Default of the older evaluators |
| [`cockpit`](models/cockpit_pilot/) | The same, plus a SAC adjustment every four seconds | Older cockpit experiments |

[Fly or train the world pilot](models/world/README.md) · [Roadmap](docs/roadmap.md) · [Atmosphere model](docs/world/README.md#the-atmosphere-model) · [Older baseline flights](docs/legacy-pilots.md#watch-the-pilots-fly)

## Reproduce and explore

- [World pilot setup, weather prerequisites and commands](models/world/README.md)
- [Training and evaluation commands](experiments/README.md) · [Packaged models and checkpoints](models/README.md)
- [Experiment log](experiments/EXPERIMENTS.md) · [Documentation index](docs/README.md)
- [Older pilot studies, paired benchmarks and gallery](docs/legacy-pilots.md) (different simulator and evaluation protocols; not directly comparable to the world-pilot results above)
- [Development and tests](docs/development.md) · [Contributing](CONTRIBUTING.md) · [Licensing status](docs/licensing.md)

<a id="legacy-studies"></a>
<a id="run-both-pilots"></a>
<a id="retained-checkpoints"></a>
<a id="keep-benchmarking"></a>
<a id="compare-training-algorithms"></a>
<a id="what-we-retained"></a>
<a id="pipeline-overview"></a>
<a id="fly-the-autonomous-pilot"></a>
<a id="watch-the-autonomous-pilot-fly"></a>
<a id="thermal-density"></a>
<a id="wind-weather-and-longer-tasks"></a>
<a id="technical-setup"></a>
<a id="how-the-final-policy-is-built"></a>
<a id="release-checkpoint-lineage"></a>
<a id="original-human-flight-imitation-pipeline"></a>
<a id="benchmark"></a>
<a id="components"></a>

## Earlier research

The complete previous README's older pilot comparisons, commands, figures and checkpoint lineage are now in [Older pilot studies](docs/legacy-pilots.md).

<a id="watch-the-pilots-fly"></a>
<a id="watch-the-completion-pilot-fly"></a>

**Archived autonomous-pilot gallery** (separate simulator and gallery draws; see [the scores and selection method](docs/legacy-pilots.md#watch-the-autonomous-pilot-fly)).

[Sparse density](docs/media/autonomous/density-05.gif) · [Moderate density](docs/media/autonomous/density-1.gif) · [Dense sky](docs/media/autonomous/density-2.gif) · [Realistic sky](docs/media/autonomous/realistic-sky.gif) · [Long circuit](docs/media/autonomous/long-course.gif) · [Surface wind](docs/media/autonomous/wind.gif) · [Multi-turnpoint](docs/media/autonomous/turnpoints.gif) · [Thermal streets](docs/media/autonomous/thermal-streets.gif) · [Measured winds](docs/media/autonomous/measured-wind.gif)

