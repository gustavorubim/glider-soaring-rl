# Preflight and recurrent policy protocol

Freeze before flight evaluation. No test outcomes in fitting or selection.

- Keep the seasonal 2023 development launches, 2024 validation and confirmation
  dates. Attempt 4, 9, 14, 21 and 27 each month of 2025 as unseen dates.
  Require a complete 13 UTC forecast by 17 UTC and a matching 16 UTC cycle
  for offline simulation. Report exclusions. Retain the prior launch rule,
  hour, deadline and turnpoint count. Fix shape, weather and initial state
  across distance choices. Use one independently generated atmosphere per
  date. No simulator seed or future cycle enters the planner.
- Train a regional soaring index from the 13 UTC weather grids to predict
  the 16 UTC cycle's valid-hour convective potential. Verify against the raw
  index and a launch snapshot. This is later model output, not observations.
  Fit flight probabilities from autonomous development flights on 40, 60,
  80 and 100 km. Select distance using the forecast only. Compare against
  60 km and the original distance on identical launches. Prefer the new
  planner only for higher completed km per offer with no loss of reserve
  finishes or increase in floor exits versus both controls for both references.
- Train recurrent PPO corrections on the same frozen motor, three matched
  seeds. Compare 131072 vs 524288 nominal seconds. Test extra weakening
  exposure and a low-height cost jointly at 524288 seconds. Do not change
  the cockpit observation contract. Freeze terminal weights. Rank seeds
  by validation finishes, reserve finishes, then lower deadline cost at
  60 km. Use the median for confirmation, legacy and planner sensitivity.
- Primary policy comparison uses 60 km, independently of planner quality.
  Score all seeds on primary and on the same dates with either sustained
  weaker lift or decay, alternating by date order. Score the representatives
  on both alternative task declarations, confirmation and 24 new legacy
  starts. Report physical finishes, continuous 300 m reserve, floor exits,
  timeouts and paired speed. Count declines and failures as zero distance.
- Require higher mean primary finishes and reserve finishes than the short
  model and both packaged policies. Require no loss on either count against
  any of the three on the deterioration panel and on representative
  confirmation and legacy checks. Require the paired 95% date-bootstrap
  interval for improvement in primary finishes over autonomous to exclude
  zero. Keep packaged pilots unchanged. No selection of a winning test seed.
