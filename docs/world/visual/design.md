# Visual prediction with a directionally consistent variometer

Starting at aa47cb8. Plan recorded before scoring any policy. Simulator research only.

1. Correct the east-only gust transient by projecting the horizontal change onto mid-step
   heading. Preserve half-response, lag, error and all dynamics. Require rotational consistency,
   correct sign, zero crosswind response and correct gust memory. Replay the previous validation
   starts and compare corrected Core and fixed camera with their archived results. This is an
   instrument correction. Its acceptance depends on the analytic checks, regardless of scores.
2. Predict the lift ahead using delivered camera detections, measured motion, the cockpit and
   forecast. Fit small networks with simulated future lift as training labels only. Evaluate on
   separate training trajectories against a camera-blind predictor, including probability error.
   Compare steering with predicted lift at arrival to Core and the fixed visual rule.
3. Continue each Core policy with PPO on the corrected simulator, adding direct, course-relative
   optical features. Compare to the same initialization and budget with those inputs zeroed.
   No fixed visual steering in either PPO arm. Use 32 updates of 64 decisions in 1,024 environments
   each, the existing Core mix, 15% training large-eddy flows and the explicit safe reward.
   Score the last update. Use the same camera range (5 km), 20 s cadence and 10 s latency.
   No thermal locations, true wind or future labels at inference.

## Split and decision

Use prior Core parents 4, 1, 2, 3, 5 with their shared finder. Use 2023–24 days for training only.
Choose on the 2025 validation starts 961000000–961004095 in normal air and 1.6× gusts.
These repeat the previous study to measure the instrument change. Illustrate outcomes from a
separate 256-start validation pool beginning at 972000000. Freeze a single challenger and all
weights before flying 4,096 confirmation starts beginning at 973000000 on disjoint dates.
Attempt the 2020 HRRR calendar in the same six regions as the thermal study. Record missing
coverage or any archive substitution before flights. Reuse the previous large-eddy volumes
only as a sensitivity test. Report outcomes by condition, common-finish speed and circling,
continuous 300 m reserve, field cutoffs, misses and timeouts. Use the thermal study's bootstrap
over training seed and region-day. The main score weights normal and 1.6× finishes equally.

Compare predictive steering and visual PPO against corrected Core. Apply the previous
[eligibility limits](../thermal/design.md#selection-and-confirmation) against Core and fixed
camera on the two primary panels, and against equal-budget PPO for the learned policy.
Rank eligible challengers by main score change plus half the paired normal speed change
in km/h versus Core. If neither is eligible, confirm the highest-ranked for diagnosis only.
Confirm Core and challenger in both primary settings, stress and large-eddy. Repeat the fixed
camera in both primary settings, and equal-budget PPO there if visual PPO advances.
Promotion requires eligibility on both splits and the previous thermal gate against Core,
including stress and large-eddy. Require a positive lower 95% bound and at least four positive
seeds for the same winning metric against fixed camera and, for visual PPO, equal-budget PPO
on confirmation. Speed qualification also requires at least 1 km/h. No retuning on confirmation.
Any camera-dependent promotion is an optional simulator profile. Core remains available.
