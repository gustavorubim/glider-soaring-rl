# World follow-up design

Record before comparing validation flights. Starting point 5d89e89.
Use the five wider pilots from the [last freeze](../robustness/freeze.json).
Keep seed 4 designated for publication. The existing weather splits and 2022
results are developmental evidence. Use no outcomes on the new dates for selection.

## Training

Run five equal-budget continuations of each parent. Every stream has 2,048
parallel environments and 20 × 64 decisions per environment, or 12,800 s
of flight time across one or more episodes. Each run sees 2,621,440 decisions.
Use the final update. Retain 15% LES, the original wider mixture, a 10 s
policy cadence and 240 s map updates. The actor never sees hidden lift.

* Extra PPO keeps the original map and reward.
* Blind masks the whole map group and skips the estimator.
* Probability fits a two-horizon predictor from corrected weather images
  for each seed. It predicts log-scaled lift and the chance that the 1 km
  cell mean usable climb meets 0.15 m/s. Subtract 0.15 times the Bernoulli
  standard deviation from predicted log lift, clipping at zero. Score
  probability calibration and cell selection separately from flight outcomes.
* Thermal changes the reward using only observations and chosen actions.
  After 60 s circling, penalize staying at less than 0.25 m/s above 600 m,
  and leaving at more than 0.6 m/s below 600 m with a negative glide margin.
* Both combines probability and thermal. No new supervisor controls the policy.

## Screening and confirmation

Use 4,096 shared 2025 validation starts per pilot and setting, starting at
980000000. The normal and full-stress panels use the same task seeds.
Rank the five continuations against the original wider pilots by the sum
of normal and stress finish and reserve gains. Break ties by normal paired
speed. Rank eligible arms first. Eligibility requires mean normal finish
and reserve losses no larger than 1 point each, losses of at most 1 km/h
on common normal finishes and at most 0.5 points extra field misses on
either panel. If none pass, confirm the top rank for diagnosis only.

Freeze the winner, all its parents, the extra PPO controls, code and archive.
Use all valid prelisted 2021 HRRR days at six sites in new states, with
the same launch filter. Score the same settings on seeds 990000000–990004095.
Promote only if eligible on both splits, stress completion gains are positive
for at least four seeds and the lower 95% paired stress completion bound
exceeds zero. Show comparisons to equal-budget PPO as well. Do not infer
a mechanism unless it beats that control. Intervals use 4,000 joint draws
of region-days and training seeds, keeping all pilots paired.

## Diagnostics

Using each of the five wider pilots on validation, separately perturb
thermal width, strength, parasitic drag, instrument errors and satellite
delay. Keep task draws fixed. Compare with full stress, which changes more
factors together. Also fly stress without automatic diversion and with
independent altimeter drift (12 m/hour SD), with and without a simulated
ground reference (8 m and 25 m residual SD). Repeat the drift pair with
the 8 m reference on fresh dates, independent of the policy choice.

For floor outcomes, compare the existing distance rule to a separate
continuation in simulation with wind, terrain and the same aircraft dynamics
toward the ranked and the nearest fields. Require arrival within 250 m while
above 50 m AGL within 180 s. This is an approach proxy, never a touchdown.
It cannot affect reward, official scores or selection. Record forced diversions,
thermal decisions and low-altitude time. Report every forecast condition.
Examples use a third seed range starting at 975000000 and never enter comparisons.
