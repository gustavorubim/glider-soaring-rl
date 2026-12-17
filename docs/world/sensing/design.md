# Design: sensing, traffic, pace and memory

Written 16 December 2026, before any flight in this study.

**Why.** On the 2021 days, 2.5 times the normal turbulence cost `wide.pt` 22.8 points of finishes and a pilot shown the
true lift 10.0. More training, bigger networks, probability maps and a reward for leaving weak lift gave little. So this study
looks at what the pilot knows about the air around it.

## Shared rules

* **Parents.** The five frozen `wide` pilots (seeds 4, 1, 2, 3, 5). Experiment 2 starts from the pilot shown the true lift.
* **Control.** Every trained arm is compared with `control`: the same parent, training stream, recipe and number of decisions
  without the change. Recipe as in the [last study](../frontier/design.md), but with 10,485,760 decisions.
  New layers start at zero effect, so every arm begins as its parent.
* **Weather.** Training days only for training. The 2025 validation days for every choice. The used-up 2021 days are for description only.
* **Flights.** 4,096 per pilot and panel. Centring settings are tuned on seeds from 955000000. All trained arms are scored
  from 956000000, and the final combination again from 957000000.
* **Panels.** `normal`, `rough-normal` (2.5 times turbulence), `calm-stress` (altered simulator with normal turbulence), `stress`.
  Large-eddy skies are added for finalists.
* **Screening.** Three training seeds (4, 1, 2). Arms that pass get seeds 3 and 5.
* **Honest inputs.** Everything a pilot reads comes from instruments, the forecast or a radio or satellite report. True lift is used only for
  labels, the critic and experiment 2, which measures information and does not propose a pilot.

## Pass rule

The score is the mean finish rate over the four panels. An arm passes if, against `control`:

1. the score gain has a 95% interval above zero (resampling region-days and training seeds),
2. no panel loses more than 1 point, and
3. field misses rise by no more than 0.25 points on any panel.

Experiment 4 passes instead if it gains at least 1 km/h on normal tasks both pilots finish, with an interval above zero, and loses no more than
0.5 points of score. Validation results are exploratory. A claim needs new days.

## 1. Thermal centring

The autopilot circles around an estimate from a small filter. It assumes a fixed measurement noise and pairs each delayed variometer reading with the
glider's present position.

* **Bound.** Give the autopilot the true best centre every 10 s. This shows what centring can be worth at all.
* **Filter.** Try fixed noise levels, a correction for variometer delay, and noise estimated in flight from the filter's own errors or
  from second-to-second changes.
* **Learned.** A small transformer reads the last few minutes of position, variometer and bank and predicts the best centre. It is trained on true centres in
  training skies.
* Screen without retraining, for both the learned and the conventional pilot. Then retrain with the best filter and the learned centre.

## 2. What is lift information worth?

Continue the pilot shown the true lift with less and less of it, refreshed every minute: true lift within 2, 5 or 10 km (our lift map beyond), the whole 24 km square
now, the whole square 5, 10 or 20 minutes old and carried with the wind, the square now plus 10 minutes ahead, and our lift map alone. Same
parent and budget of 5,242,880 decisions, three training seeds.

## 3. Other gliders

Three gliders flown by the conventional pilot share each sky, half the time on the same task and otherwise on a rotated one. The pilot
receives their position, height, average climb and last completed climb, 10 s old, within 30 km, with 10% of reports missing. Score with the same task,
a rotated task and nobody else flying.

## 4. Pace

The finish-time bonus and the clock cost are equivalent apart from a constant, so one number is swept. The bonus is 6 today. Try 12, 20 and 32.

## 5. Short-term memory

Every arm reads the same record: position, variometer and bank each second, plus 14 cockpit values each decision.

| Arm | Memory |
|---|---|
| `window` | Plain network over the last 32 decisions (5.3 min) |
| `former` | Transformer over the same 32 decisions |
| `gru` | Recurrent network carried through the flight |
| `xl` | Transformer that also carries its past activations forward (Transformer-XL) |
| `grouped` | No memory, with the same training batches as the two carried arms |

`window` and `former` are compared with `control`, `gru` and `xl` with `grouped`.

## Combination

Train one pilot with every passing change that a real cockpit could have, five seeds, and score it on fresh validation tasks.

Added at 20:05 on 16 December, after three seeds of `filter` and five of `learned` had passed and before the combination was trained:

* `both` runs the learned centre on top of the chosen filter. The two repair the same fault, so their gains may not add up.
* `wide`, `control`, `learned` and `both` fly the six panels on new validation tasks (957000000), five seeds each.
* `both` is chosen only if its score beats `learned` there with a 95% interval above zero. Otherwise the simpler `learned` is the finalist.
* The finalist, its rule and the code are frozen before any pilot flies the sealed 2022 days.

## Notes added while the runs were going

* An independent code check found the trainer identical to `world_train.py` for `control` and the memory networks aligned between flying and
  training. It also found that the true 2 km patch stays where it was drawn for up to a minute, so `info-2km` really means about 1 km.
* Perfect centring is tested with a pilot that has not seen such readings before, so it is a guide and not a strict limit.
* Other gliders share the pilot's glider type and altimeter error, which makes height comparisons slightly too good.
* Published sailplane measurements suggest turbulence between our two settings. A panel at 1.6 times (`rough16`) is added for finalists. It
  was not part of the original plan.
