# When to change course

Recorded on codex/trust-and-planning from e915695 before training or scoring. Simulator only.
Keep the five frozen Core parents and Predictive networks (4, 1, 2, 3, 5), the corrected
variometer, guard, aircraft, optical errors, cruise eligibility, tracks and Predictive steering
gain. Test three additions independently. No changes to the simulator or shipped pilots.
A blank camera leaves the Core command unchanged. Never give a pilot the degradation mode,
hidden weather, counterfactual labels or training date.

1. **Confidence** learns when to accept Predictive's proposed change versus continuing with
   Core. Fit the expected advantage of changing track from detection age, coverage, forecast,
   instrument data and predicted score differences. Decline weak proposals.
2. **Online** updates the pilot's confidence in forecast lift from recent completed predictions
   near the flown path. Match a previous forecast spatially and in time to later GPS and
   netto readings. Shrink toward a training prior when the evidence is thin, decay old
   evidence and clear all memory between flights.
3. **Risk** predicts downside air motion for each track. Discount tracks with weak lower tails
   or poor recovery options, especially when altitude is scarce. Use reported height, glide
   performance, estimated lift and nearby field information.

Use separate training streams per seed on 2023–24 weather. Share at most 512 × 1,024
Core steps per seed to build labels and priors for all three options. Vary camera quality
by flight as in the route study. Use the explicit World safe reward. Train small supervised
heads on top of the existing RL pilot. Use the final update, no search. Report diagnostics on
whole dates withheld from fitting the heads. Those dates are within the original training
climate and are not an independent test of Core or Predictive.

## Evidence and decision

* Each panel uses identical tasks, 4,096 starts per seed, 1,536 aircraft at once. On 2025
  validation use 961000000–961004095. Verify archived Core and Predictive control files
  against their published checksums. Core ignores optics and flies once per gust setting.
* Use the previous four primary panels, standard and mixed optics each at normal and
  1.6× gusts. Give each panel equal weight. Compare paired completion, continuous 300 m
  reserve, missed fields, field cutoffs, timeouts, speed and circling on common finishes.
  Report each condition and the preflight screen. Compute paired 95% intervals over
  region-days and training seeds, 4,000 draws. Count identical tasks only once per draw.
* Against both references on both splits, lose at most 0.5 points on primary completion,
  standard normal completion and standard normal reserve, and 0.5 km/h on paired
  standard normal speed. No more than 0.25 points of additional missed fields on any
  primary panel. Among validation passers nominate the highest primary completion.
  Break ties by mixed completion then declaration order. If none qualify, follow the
  top candidate for information only.
* Freeze validation, nominee, code, weights and weather before new flights. Reserve the
  alternating unused 2019 dates in the six previous regions, rotated three sites to avoid
  adjacent dates at the same site. Record missing dates. Use 993000000–993004095 for
  confirmation. All five pilots fly all four primary settings. Also test the nominee
  and both controls with displaced clouds in ordinary air and mixed optics under stress.
* Only the nominee can be promoted. Require positive lower 95% bounds for primary
  completion and at least four positive seed differences against each reference on
  confirmation. Lose at most one point of completion to either on displaced and stress
  panels. No substitutions or post-test tuning. Core stays the camera-free default.
* Separate illustration pool 992000000–992000255 on validation weather. Show both a win
  and a loss against Predictive if available. Verify standalone replays.
