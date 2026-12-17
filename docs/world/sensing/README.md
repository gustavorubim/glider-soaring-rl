# What should the pilot know about the air around it?

[Design, written before the flights](design.md) · [All results](results.json) · [Choice of finalist](choice.json) · [Sealed test](sealed.json) · [Earlier study](../frontier/README.md)

**A small network that finds the thermal's centre is the one change that clearly helps.** It reads the glider's own position,
variometer and bank, and tells the autopilot where to circle. Over four kinds of weather the pilot finished 3.9 points more tasks than an
equally trained control, and flew 1.6 km/h faster. Memory networks, reports from other gliders and bigger speed bonuses did not help.

## The sealed test

**It passed on weather no pilot had flown, and [`core.pt`](../../../models/world/README.md) is now the recommended pilot.** We locked the weights, code and
[rule](freeze.json), then flew 93 forecast days from 2022 in six new states once. Flyable tasks came from 85 of them.

![Tasks finished on the sealed days](sealed.png)

| Panel | Conventional pilot | `wide`, previous default | Control | Learned centre | Against control | Against `wide` |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 58.4% | 75.0% | 75.4% | **77.5%** | +2.1 (+1.2 to +3.1) | +2.5 (+1.5 to +3.6) |
| 2.5 times turbulence | 39.1% | 49.3% | 53.5% | **60.0%** | +6.5 (+4.9 to +8.1) | +10.8 (+9.5 to +12.0) |
| Altered, normal turbulence | 31.0% | 42.5% | 43.8% | **47.1%** | +3.3 (+2.4 to +4.1) | +4.6 (+3.7 to +5.4) |
| Altered (stress) | 15.3% | 20.8% | 24.6% | **30.6%** | +6.0 (+5.1 to +7.0) | +9.9 (+8.4 to +11.4) |
| Large-eddy skies | 37.6% | 52.0% | 52.5% | **54.0%** | +1.5 (+0.5 to +2.5) | +2.0 (+0.9 to +3.0) |
| 1.6 times turbulence | 52.6% | 68.7% | 69.7% | **73.0%** | +3.3 (+2.3 to +4.4) | +4.3 (+3.3 to +5.5) |

* **The score rose 6.9 points over `wide`** (6.3 to 7.6), and by 6.3 to 7.7 in each of the five seeds. It rose 4.5 points (3.9 to 5.1) over the control, so the learned centre
  itself gives about two thirds of the gain and the extra training the rest.
* **It is 1.3 km/h slower than `wide`** on normal tasks both finish (0.8 to 1.8). The locked limit was 2. It is 1.6 km/h faster than the control.
* **It misses landing fields no more often:** no change in normal air, and 0.6 to 0.9 points fewer misses on the other three main panels.
* **The gain is largest in weak and windy weather.** In normal air it is positive in all seven conditions, and clear in weak lift (+4.6), wind (+3.2), fading days (+2.4) and
  blue days (+2.0). With cumulus, high cloud and streets the intervals include zero. At 1.6 times turbulence it is clear in all but streets, which had only 56 tasks.
* **It falls just short of the [original targets](../../roadmap.md):** 77.5% finished (target 80%) and 70.4% never below 300 m (target 75%).

The conventional pilot and the breakdown by condition were [added after the locked comparison](sealed-context.json). These days are now used up.

![Change in score from each experiment](scores.png)

## How we compared

Every new pilot continued one of five `wide` pilots for 10,485,760 decisions. The control did the same without the change. Each flew the same 4,096
tasks per panel on the 2025 validation days. The score is the mean finish rate over four panels: normal, 2.5 times the normal turbulence, the altered
simulator with normal turbulence, and the altered simulator in full. Intervals resample days and training seeds. The [pass rule](design.md#pass-rule)
was fixed first.

| Change | Seeds | Score change | Normal speed (km/h) | Verdict |
|---|---:|---:|---:|---|
| **Learned centre** | 5 | **+3.88** (+3.20 to +4.56) | +1.59 (+1.06 to +2.09) | **Pass** |
| Better filter | 5 | +1.17 (+0.53 to +1.82) | +1.15 (+0.23 to +2.05) | **Pass** |
| Hears three other gliders | 3 | +0.13 (−0.36 to +0.66) | −0.06 (−1.84 to +1.07) | Fail |
| Speed bonus 12 (control has 6) | 3 | +0.50 (0.00 to +0.97) | +0.55 (−0.78 to +1.63) | Fail |
| Speed bonus 20 | 3 | −0.30 (−0.93 to +0.30) | +1.19 (−0.64 to +2.71) | Fail |
| Speed bonus 32 | 3 | −0.59 (−1.14 to 0.00) | +1.18 (−0.42 to +2.24) | Fail |
| Memory: window | 3 | 0.00 (−0.65 to +0.62) | −0.07 (−2.21 to +1.33) | Fail |
| Memory: transformer | 3 | +0.19 (−0.65 to +0.98) | −0.12 (−2.49 to +2.18) | Fail |
| Memory: recurrent (GRU) | 3 | +0.19 (−0.32 to +0.69) | −0.65 (−1.32 to +0.17) | Fail |
| Memory: Transformer-XL | 3 | −0.41 (−1.25 to +0.56) | −0.12 (−0.89 to +0.46) | Fail |

The speed bonuses had to gain at least 1 km/h to pass. The recurrent network and Transformer-XL are compared with a control that used the same training batches.

## 1. Thermal centring

The autopilot circles around an estimate from a small filter. We first gave one unchanged pilot the true best centre every 10 seconds. That
added 2.8 points in normal air and **18.8 points in 2.5 times turbulence**. So in rough air, most of the loss comes from circling in the wrong place, not from poor decisions.

![Centring settings flown with one unchanged pilot](centring.png)

Network 1 guesses a single point. Network 2 is the one described below, and *hold* is its cost for moving the centre.

Changing the filter recovers little of that. The learned centre recovers more. It is a transformer over the last 32 records of ten seconds each. It estimates
the lift on 121 circles around the glider and picks the best. It trained on 999,000 moments in training skies, with the true lift as the answer.
It must gain 0.5 m/s of lift to move the centre by 100 m, which stops it jumping between neighbouring cores.

On new validation tasks (957000000), five seeds each:

| Panel | `wide`, today's default | Control | Learned centre | Against control | Against `wide` |
|---|---:|---:|---:|---:|---:|
| Normal | 77.5% | 78.1% | **79.4%** | +1.3 (+0.6 to +1.9) | +1.9 (+1.2 to +2.6) |
| 2.5 times turbulence | 54.0% | 58.8% | **64.3%** | +5.6 (+4.4 to +6.9) | +10.4 (+8.2 to +12.5) |
| Altered, normal turbulence | 47.6% | 49.0% | **52.0%** | +3.0 (+1.9 to +4.0) | +4.4 (+3.4 to +5.4) |
| Altered (stress) | 25.1% | 29.2% | **35.3%** | +6.1 (+4.9 to +7.3) | +10.2 (+8.6 to +11.9) |
| Large-eddy skies | 59.1% | 59.5% | **61.0%** | +1.5 (+0.7 to +2.4) | +1.9 (+1.0 to +2.8) |
| 1.6 times turbulence | 72.1% | 73.3% | **75.8%** | +2.6 (+1.7 to +3.5) | +3.8 (+2.9 to +4.7) |

* **It is slower than `wide`** by 1.3 km/h on normal tasks both finish (0.7 to 1.9). Long training costs speed and the learned centre wins back about half.
* **The gain is smaller in realistic air.** Published sailplane measurements put real turbulence between our normal and 2.5 times settings, so the 1.6 times panel
  is the fairer guide. The large-eddy gain was +1.2 (0.0 to +2.3) on the first set of tasks.
* **Adding the better filter** to the learned centre changed the score by −0.24 (−0.97 to +0.45), so the simpler pilot went forward.

## 2. What is lift information worth?

These pilots were shown the simulator's true lift, which no cockpit has. They measure what a perfect sensor could be worth.

![Finish rate by radius and age of the true lift](information.png)

| True lift shown | Score change | Normal speed (km/h) |
|---|---:|---:|
| Within about 1 km | +11.5 (+10.3 to +12.6) | +7.0 |
| **Within 5 km** | **+14.6** (+13.0 to +16.1) | +12.4 |
| Within 10 km | +14.8 (+13.3 to +16.3) | +12.4 |
| Whole 24 km square | +15.0 (+13.4 to +16.5) | +11.9 |
| Whole square, and ten minutes ahead | +15.3 (+13.9 to +16.7) | +11.9 |
| Whole square, 5 minutes old | +7.7 (+6.4 to +9.1) | +5.4 |
| Whole square, 10 minutes old | +3.0 (+1.9 to +4.1) | +2.0 |
| Whole square, 20 minutes old | −0.3 (−1.2 to +0.6) | −0.7 |

**Near and fresh beats wide and old.** Five kilometres hold nearly all the value, half of it is gone in five minutes and all of it in twenty.
A forecast adds nothing to a live picture. This points to a sensor on the glider, such as a camera watching nearby clouds, and away from better satellite maps.
The thermals' lifetime in our simulator sets how fast the value fades, and [our climbs last 15 to 35% longer](../calibration.md) than real ones.

## 3. Other gliders

Each pilot heard the position, height and climb of three gliders within 30 km, ten seconds late and with 10% of reports missing. Half flew the same task. It did not
help. Three gliders over a large area probably seldom mark lift within 5 km, which would fit the result above. A busy contest day was not tested.

## 4. Speed

![Speed and score for each finish-time bonus](pace.png)

Bigger bonuses bought about 1.2 km/h on average, but the seeds disagreed too much to rely on it. Better centring gained more speed, and more finishes.

## 5. Memory

None of the four networks helped when their output was simply added to the pilot. The learned centre reads the same kind of record and does help, because it is trained directly on
where the lift is. The memory networks were tested for a match between flying and training, so this is unlikely to be a bug. They were trained for one budget and size only.

## Limits

* The five sections above were measured on 2025 validation days that earlier studies also used. Only the learned centre has a sealed test.
* The learned centre was tuned with one pilot. Its training skies have the simulator's own thermals, with no large-eddy skies.
* The gust model is probably too smooth in normal air, and too rough inside thermals at 2.5 times. This rests on a few published measurements
  ([Greiner and Würz 2022](https://link.springer.com/article/10.1007/s00348-022-03506-6), [Luce and Yabuki 2025](https://amt.copernicus.org/articles/18/1193/2025/)), not on our own recordings.

## Reproduce

Needs the weather files described in the [model card](../../../models/world/README.md) and the five `wide` pilots. Results go to `experiments/results/world/sensing`.

```bash
python experiments/world_sense_centre.py tune     # settings with an unchanged pilot
python experiments/world_sense_centre.py map      # train the learned centre
python experiments/world_sense_study.py --arms control learned --seeds 4 1 2 3 5
python experiments/world_sense_report.py table
python experiments/world_sense_weather.py         # the 93 sealed days
python experiments/world_sense_sealed.py freeze
python experiments/world_sense_sealed.py fly
python experiments/world_sense_sealed.py report
python experiments/world_sense_context.py fly     # conventional pilot, conditions and chart
python experiments/world_sense_context.py write
```

This study added options to `soaring_rl/world/`. All are off by default, and flights without them match the old simulator within rounding. The sources of earlier studies are
locked by hash, so rebuild the robustness report from commit `14feda6` and the frontier report from commit `fc80b8c`.
