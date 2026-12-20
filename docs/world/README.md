# The honest pilot: results

A learned pilot that flies cross-country in a simulator built from real forecast days. It sees only what a
glider pilot could have: instruments, a notebook of its own climbs, and delayed weather data. It is never
told where the lift is. [Run it or retrain it](../../models/world/README.md).

The [December 20 decision](december/README.md) retains Core with corrected navigation
and finder reset. Results below describe the revisions on which they were measured.

The [detour study](trust/README.md) tested confidence, in-flight calibration and lower-tail
planning. Confidence finished 78.15% against Predictive's 77.98% on new days. The paired
interval includes zero. No new pilot was promoted.

The [camera reliability study](routes/README.md) compared Core, Predictive and a learned route
ranker. Both camera pilots gained with fresh, aligned detections. Neither showed a clear gain
under mixed errors. Keep Core as default and Predictive as the optional simulated camera pilot.

The [visual forecast study](visual/README.md) corrected an east-only gust response in the variometer.
Predicting lift at arrival raised the main completion score by 1.45 points over corrected Core on new days.
Use `--pilot predict` for simulated camera flights. Prior scores and animations use their recorded physics.

The [six earlier studies](thermal/README.md) added an optional simulated cloud camera to Core. It improved
completion mostly in rougher air. The study also found a heading dependence in the simulated variometer.

In the [sensing study](sensing/README.md), a small network that finds the thermal's centre
raised finishes by 2.5 points in normal air and 10.8 in very rough air on sealed days, and its pilot is now the default.

The [six-region study](frontier/README.md) tests longer training and a pilot without the lift map.
The no-map pilot's gain appears only in very rough air.

The [follow-up study](robustness/README.md) separates the effects of further PPO training,
the shared diversion controller and instrument error. Scores and animations below describe
the original simulator at `7f37c64`, before the scan timing, launch altimeter and variometer corrections.
Those corrections moved three original pilots by −0.9, +0.4 and −0.3 points on 4,096 repeated validation flights
each. Every interval includes zero, so the comparisons below should still hold.

![Tasks finished on the locked 2026 test](benchmark.png)

## The locked test

We chose the pilot on 2025 validation days, recorded [file hashes](frozen.json), then opened the 2026 test once.
Every pilot flew the same 4,096 tasks over 75 region-days. Brackets show the range over five training seeds.

| | Conventional pilot | **Learned pilot** | Five seeds | Same training, shown the true lift |
|---|---:|---:|---:|---:|
| Tasks finished | 61.5% | **74.0%** | 72.9 to 74.0 | 79.1% |
| Finished, never below 300 m | 55.8% | **68.8%** | 67.7 to 68.8 | 74.9% |
| Failures that reached a landing field | 97.4% | **99.1%** | 97.9 to 99.1 | 98.4% |
| Crashes away from a field | 1.0% | **0.2%** | 0.2 to 0.6 | 0.3% |
| Average speed of finished tasks | 73 km/h | **78 km/h** | 77 to 80 | 86 km/h |

- **The gain is 12.5 points** (95% interval 10.7 to 14.5, resampling whole days). On the 2,376 tasks both finished it was
  15% faster: 80.5 against 69.9 km/h.
- **It wins in all seven flying conditions, from all five training seeds.** Every interval is above zero.
- **The conventional pilot is a fair rival.** It flies MacCready speeds, centres thermals and plans final glides, uses the same
  inputs and autopilot, and had 100 rounds of automatic tuning.
- **The repository's older default pilot finished 47.3%.** It keeps its own inputs, which include a hint drawn from the
  true lift, and it was never trained here, so this shows the two worlds differ more than which pilot is better.

### When things change

| Test | Conventional | Learned | Shown the true lift |
|---|---:|---:|---:|
| Kansas, never used in training | 70.9% | **85.0%** | 90.8% |
| Duo Discus, a glider never used in training | 63.2% | **74.1%** | 79.8% |
| Air from a detailed flow simulation instead of fitted thermals | 43.5% | **56.6%** | 70.0% |
| Altered simulator: 2.5 times the turbulence, narrower, weaker thermals, draggier glider, larger errors | 20.0% | **22.5%** | 40.4% |

**The altered simulator is the weak spot.** Everyone does badly there, mostly because of the turbulence
([later test](frontier/README.md#3-which-changes-make-the-simulator-difficult)). The learned pilot is ahead overall but behind on
windy, cloud street and high cloud days, where the differences are within chance.

### Against the roadmap's targets

| Target | Result |
|---|---|
| 80% of tasks finished | **Missed:** 74.0%. Being shown the true lift gives 79.1% |
| 75% finished above 300 m | **Missed:** 68.8% |
| Beats the conventional pilot in every condition | **Met** on the main test. **Not met** in the altered simulator |
| At least as fast as the conventional pilot | **Met:** 15% faster |
| 99% of failures reach a landing field | **Met by the chosen pilot** (99.1%), not by its four sibling seeds (97.9 to 98.4%) |

## Watch it fly

The flight nearest the median finishing time in each condition, all from the locked test. Green is the real
lift, for the viewer only. Orange is the pilot's own estimate. White squares are landing fields.

| | |
|---|---|
| ![Cumulus](../media/world/cumulus.gif) | ![Blue](../media/world/blue.gif) |
| ![Streets](../media/world/streets.gif) | ![Weak](../media/world/weak.gif) |
| ![Windy](../media/world/windy.gif) | ![Fading](../media/world/fading.gif) |
| ![High cloud](../media/world/highcloud.gif) | ![Kansas](../media/world/kansas.gif) |

A typical failure: the sky dies and the pilot lands in a field.

![Field landing](../media/world/field.gif)

The replays fly each task again. The blue, windy and field-landing flights drift slightly from the scored ones because
graphics-card rounding depends on how many gliders fly at once. They end the same way. [Case list](../media/world/cases.json).

## The atmosphere model

![Near-term atmosphere model](../media/world/atmosphere.gif)

We built two things: a flow simulation that runs a 25.6 km square of air 35 times faster than real time on an RTX 4070,
and a small network that guesses nearby lift from the pilot's data.

- **The flow simulation works.** Its turbulence matches textbook values. It shaped the training sky and supplies a separate test.
- **The lift guess is weak.** Its best 5% of squares hold 13% more usable climb than average on fitted skies. In the
  flow simulation above, its pattern barely matches what happens.
- **It does not help the pilot.** Trained without it, a pilot finishes just as often.
- **The limit is the data, not the computer.** A forecast of single thermals needs a 1 to 2 km picture of the moving air to start
  from, and then lasts 20 to 35 minutes. A cloud picture 6 to 17 minutes old doesn't contain that.
  [Full study](predictability.md).

## What mattered in training

One training seed per change, 4,096 validation flights, compared with the same short recipe. The five final seeds
differ by about a point, so treat anything under 2 points as no clear effect.

| Change | Points of finishes |
|---|---:|
| Learn from scratch, without copying the conventional pilot first | **−16.7** |
| SAC instead of PPO, same computing time (unstable, probably under-tuned) | **−18.3** |
| Decide every 20 s instead of 10 s | **−5.9** |
| Earlier reward: shorter horizon, less weight on finishing and reserve | **−2.1** (−3.8 with the reserve) |
| Predict the hidden state as an extra task | −2.0 |
| Critic that can't see the hidden state | −1.8 (−3.1 with the reserve) |
| No forecast and no lift map | −0.9 |
| No notebook of past climbs | −0.6 |
| Decide every 5 s | −0.5 |
| No lift map | 0.0 |
| Teacher that sees the true lift | +0.2, and 5 km/h faster |

**More training won't reach the targets.** Five pilots voting, a further 60 million decisions, and a network three times larger
each landed within 0.5 points of the chosen pilot on 8,192 flights. On validation days 14% of tasks beat even the
pilot shown the true lift.

A recurrent network was stopped early because it trained five times slower, so whether longer memory helps is still open.

## Does it use its inputs?

Mostly its own instruments. We changed one input at a time, then flew 4,096 tasks with each group of inputs blanked.

- **Sensible:** with 600 m more height it flies faster and starts far fewer climbs. After strong climbs it speeds up and gets pickier.
  Low down with no field in reach, it circles more.
- **Costly to lose:** height, speed and variometer (77 points), the climb in progress (8) and the route (2).
- **Barely used:** the forecast, wind, past climbs, landing fields and lift map each cost a point or less.
- **Wrong way round:** a stronger forecast makes it fly slightly slower. Moving the best mapped lift from left to right does not turn it.

[Full study](behaviour.md).

## How far to trust this

- **It is a simulator.** It was tuned to large-eddy flow and to climb and glide statistics from Florida contest logs.
  Climb rates and speeds are close, but climbs last 15 to 35% longer than in real flights. [Comparison](calibration.md).
- **No real flight has been flown or replayed with this pilot.** Flight logs were used only for those statistics.
- **Flat land only.** No ridge lift, wave, sea breeze, airspace or traffic.
- **Landing fields are invented**, not taken from real land cover.
- A rule in the shared autopilot turns every pilot towards a field before it slips out of reach. Without it, about 8% of flights crashed.
- [Simulator audit](audit.md) · [All scores](benchmark.json) · [Experiment log](../../experiments/EXPERIMENTS.md)
