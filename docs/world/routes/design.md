# Trusting clouds and learning which track to fly

Recorded before scoring, starting at 991b84b. The question is how much of Predictive's benefit
survives bad cloud cues and whether learning to rank routes is better than its fixed decision rule.
Simulation only. Keep the corrected aircraft, hidden atmosphere, weather feeds and field guard fixed.

## Pilots

Compare five matched Core parents (4, 1, 2, 3, 5), the corresponding frozen Predictive pilots and
one new route policy per parent. Start with the published predictor and Core policy. Train a
categorical seven-track policy with PPO, an auxiliary future lift prediction loss and a ranking
loss from counterfactual tracks. Use actual flight rewards for PPO, taking full tasks into account
via the value function. Only the training targets and critic may use hidden atmospheric information.
Keep Core's cruise eligibility rules and centre finder. Never feed the policy a reliability setting,
the source of a detection or an unobserved target. No camera means no adjustment to Core.
Use the full explicit World safe reward, 32 × 64 × 1,024 decisions per seed and the last update.
No selection among checkpoints. Training weather is 2023–24 only. Use training-time variation in
visibility, false cues, latency and loss of coverage. Preserve independent noise streams.

## Optical interventions

The current camera already has noise, missed reports and 10 s latency. Hide half its sectors at each
exposure for a sparse view. Add 60 seconds of delivery lag for a stale view. For a false view replace
the optical scene with the local renderer displaced horizontally by over 20 km. This preserves the
regional atmosphere while breaking precise spatial alignment. For mixed degradation combine random
sector replacement, the extra lag, missed detections and occasional two-minute outages. Never move
the actual flight or alter the weather. Carry image age and the original capture pose through delays.
Use blank frames for lost coverage. Isolate sparse and stale effects on validation. Test false cues
separately on both splits. Exercise camera-off fallback with tests and paired flights.

## Evidence

Use 4,096 starts per seed and setting, by exact task, on 2025 validation starting at 961000000.
Reuse only hash-checked nominal validation results from the prior study for Core and Predictive.
Core does not read the sensor. Use its one set of flights at each gust level for all sensor changes.
Separate 256-start demo pool at 982000000. Freeze code, weights, scores and archive before the first
independent flight. Use 983000000–983004095 for confirmation on previously unused 2019 HRRR dates in
the six regions of the preceding study. Record any coverage substitutions before scoring.
No tuning on confirmation. Score the single challenger even if ineligible.

The primary completion score equally weights normal and 1.6× gusts, each with the usual camera
and the mixed camera. Use paired 95% intervals over training seed and region-day with 4,000 draws.
The false view in ordinary air and stress with strong gusts and the mixed view are extra confirmation
panels. Report conditions, continuous 300 m reserve, field cutoffs, missed fields, timeouts, common
finish speed and circling. Compare matched outcomes to both Core and Predictive.

## Decision

Promote the learned ranker as an optional camera profile only if all of these pass.

* On validation and confirmation, against both baselines, lose at most 0.5 points of primary
  completion, nominal normal completion or nominal normal reserve. Lose at most 0.5 km/h of paired
  nominal speed. Add at most 0.25 points of missed fields in any primary setting.
* On confirmation gain primary completion against both with a positive lower 95% bound and
  at least four positive seeds out of five against each. No speed-only promotion.
* In the false and mixed-stress confirmation panels, lose at most one point of completion against
  either reference. Retain Core as the camera-free default. Treat any deterioration with false
  cues as a limitation even if within the tolerances.
