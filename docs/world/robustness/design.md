# World pilot robustness study

The starting point is merge 7f37c64. The original five World pilots and the
privileged reference come from the [previous freeze](../frozen.json).
Seed 4 stays the designated pilot throughout. All conclusions concern simulation.

## Decisions fixed before confirmation

* Score 4,096 paired flights per pilot and panel. Use 2025 validation days for
  selection. Do not select on the published 2026 flights or Kansas.
* Use five paired PPO continuations for each cell of a two-by-two experiment.
  Cross the original skies or a mixture of simulator shifts (0, 0.5, 1, 0.5)
  with optional privileged guidance from the frozen upper pilot. Keep 15%
  large-eddy training in every arm. Each continuation sees 2,097,152 decisions.
  Use the last update, with no checkpoint selection during training.
* The baseline for promotion is the unmodified parent of each continuation.
  The equal-budget control separates changing the training recipe from simply
  taking more updates. The original parents already share conventional imitation
  and a privileged critic. The guidance is an additional loss during training.
* Choose one recipe by mean validation change across the five seeds. Require
  normal finish and reserve losses no larger than 1 percentage point each,
  paired speed loss at most 1 km/h, and no-field risk increase at most 0.5
  points on either panel. Rank eligible recipes by the sum of the four
  finish and reserve gains on the two panels. Break ties by paired normal speed.
  If none qualify, confirm the best sum for diagnosis only.
* Compare simulated field routing with no guard, the original 800 m distance
  margin, a 1,550 m margin and a simulated preflight height reference with
  8 m residual standard deviation. Also force offsets of -40, 0 and +40 m
  with the same skies, and repeat +40 m with the larger margin. Choose the
  margin or reference with fewer stress no-field outcomes provided it meets
  the same normal flight constraints. This is a separate sensor/controller
  experiment on seed 4. Never credit this change to the policy.
* Freeze the recipe, weights, code and archive before opening the confirmation
  panel. Use April through October 2022, 16 preselected dates per region in
  Florida, Georgia, Texas and Illinois. Exclude days only for missing data and
  apply the same launch filter as training. Use all five source seeds again.
  A pilot replacement needs the same loss limits on confirmation, an improvement
  in stress finishes in at least four seeds, and a positive lower bound for the
  paired stress completion gain. Keep the published checkpoint otherwise.

## Outcomes

Compare physical completion, completion with a continuous 300 m reserve,
field in reach at the floor, no field in reach, timeout and guard intervention.
Report paired speeds and circling on common finishes, and 95% intervals
resampling whole region-days and training seeds. Condition tables use the
forecast labels. A field in reach is a distance proxy. No approach or touchdown
is simulated. A launch-field reference is a hypothetical extra measurement.

Both validation and confirmation use the corrected simulator for all arms.
The two panels share seed numbers and differ in the severity of the simulator
perturbations. The 2022 panel checks transfer to earlier weather in known
regions. Its two variants are correlated. Further experiments need new dates.
