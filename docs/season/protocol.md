# Seasonal simulator protocol

Freeze these comparisons before evaluating any policies. Every task is declared by
the same deterministic function. All flight decisions come from each policy.
Human track data calibrate aggregate weather proxies only.

- Attempt five preset dates each month (2, 7, 11, 19, 25) in 2023–2025 at the
  Florida archive location. Require the complete 13 UTC forecast by 17 UTC,
  using Last-Modified plus one minute as the delivery proxy. Record missing
  dates outside the planner denominator. The first three January 2023 dates
  and 15 later dates were unavailable. Use 2023 for policy training only.
  Use the available 2024 days numbered 2 and 19 for validation, 25 for
  confirmation, and 7 and 11 for probability calibration. Reserve all 2025
  dates for the final comparison. One declaration per day at most.
- Consider 17, 18 and 19 UTC. Require forecast depth ≥900 m, heating ≥140 W/m²
  and 925 hPa wind magnitude ≤9 m/s at the launch hour. Count contiguous
  hours through 22 UTC at depth ≥700 m, heat ≥80 and wind ≤10. Require at
  least two hours. Estimate each hour's distance as
  29 × ((min(depth,2200)/1500) × (min(heat,500)/300))^(1/3) ×
  max(0.45,1−0.047×wind). Subtract half the last hour, multiply by 0.85,
  round down to 5 km, cap at 120 km and decline under 30 km. Pick the
  longest declaration, earliest on ties. Use a date-based count of 1–3
  turnpoints. These are synthetic test assumptions, not flight rules.
- Use the lowest equal-date development loss among six thermal models
  against the seven earlier development days, with eight flights per
  date. Report the comparison on the three other archive dates and
  repeat the two packaged pilots on the stationary weather model.
  No simulated weather residual, hidden thermal or future actual reading
  enters the declaration. This benchmark tests limited forecast inputs,
  not precipitation, airspace, traffic or landing suitability.
- Primary flights use independently seeded forecast errors, imperfect
  instruments and evolving lift. Give each accepted test offer one
  challenge in rotation (weaker lift, blue sky, extra wind, weakening
  lift, low launch, instrument dropout). Give alternate accepted offers
  one stress test in rotation (100 m cores, high wind, sparse lift, zero
  plume heating). Score 24 fresh legacy starts across both old weather
  generators and six families separately. Do not pool panel scores.
- Compare eight residual training recipes plus direct cockpit PPO and SAC.
  Allocate 131072 nominal seconds per run, three seeds, with 6 primary,
  3 challenge and 1 stress launch per randomized block of ten. Additional
  recovery drills apply only to designated curriculum arms. This is a
  short training comparison. The direct pilots have no inherited weights.
  Freeze terminal checkpoints. Use all seeds on validation and primary
  test, and the median validation seed (finishes, reserve, then lower
  deadline cost) on confirmation, challenges, stress and regression.
- To advance, require higher mean test finishes and reserve finishes than
  both packaged pilots, and no loss on either count versus either reference
  on confirmation, challenge and regression. Report per-seed variability,
  time, speed and handling alongside these counts. Do not change the
  default on the basis of this study. A 90% completion rate is an aspiration.
- Separately measure home and alternate arrivals for the packaged pilots
  using the previous 500 m virtual destinations. Never credit an abort as
  a task finish. Fit probability estimates only from the dedicated 2024
  calibration offers. Use Brier score on accepted 2025 declarations.
  Include zero kilometres for declines, floor exits and timeouts.
