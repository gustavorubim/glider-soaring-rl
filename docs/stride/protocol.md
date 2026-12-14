# Strategic transfer, thermal choice and preflight risk

Frozen before training or scoring. Start at e79933d. Do not change packaged pilots.

1. Compare the original Strategic PPO (4×), mixed training only, predictive
   cues only and both changes. Keep the frozen 1 Hz motor, 32 s actions,
   rewards, PPO settings and 524288 nominal seconds. Pair seeds 381000000,
   382000000 and 383000000, using the final checkpoint for every seed.
   Verify the previous three weights. Also run Autonomous and Cockpit.
   Mixed blocks contain four seasonal draws, three regional 2023 launches
   and three changing or shifted legacy starts. Predictive inputs rank
   candidate clouds left, ahead and right by estimated arrival energy and
   route cost. They cannot read simulator truth or control the aircraft.
2. Use the archived Venture dates with new simulator draws for every panel.
   These dates have been studied before. Use 35 accepted 2023 days for
   development. Confirmation uses the six 2024 confirmation days. Primary
   uses both draws on 41 accepted 2025 dates at 60 km. Fading uses both
   draws on the first accepted date per month with the same 60 km task.
   Legacy uses 24 new tasks across six families and two skies. Score all
   training seeds in every evaluation panel. No checkpoint selection.
3. Fit separate completion and reserve models for each pilot family using
   only 2023 flights at 40, 60 and 80 km with one training seed rotated
   by date across learned pilots. Use the early forecast only. Refit on
   100 paired bootstrap samples of development dates. Rank by expected
   completed km subject to 20th percentile finish and continuous reserve
   probabilities of at least 0.50 and 0.35. Use 40 km if none qualify,
   recording exceptions. Restrict options to 38 km/h times the window.
   Retain the same launch decisions for all planners. Compare with fixed
   60 km and the previous Horizon v2 rule. Reuse matching flights.
4. Score physical finishes, continuous 300 m reserve finishes, floor exits,
   timeouts and common-finish course speed. Average seeds and draws within
   date before 10000 paired bootstrap resamples. Require a candidate to
   beat all three references on both primary counts, a strictly positive
   95% lower completion bound versus Strategic and Autonomous, and no
   regression in either rate versus the best of the references on
   confirmation, fading or legacy. A planner must improve completed km
   per offer without sacrificing reserve finishes or increasing floor
   exits against both controls on all three reference pilots. Do not
   promote on shaped reward. Keep all results in simulation.
