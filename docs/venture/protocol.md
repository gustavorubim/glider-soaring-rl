# Forecast, feasibility and policy selection

Freeze these rules before scoring. Do not edit either packaged pilot.

1. Use the previous 35 development launches from 2023, seven validation and
   six confirmation launches from 2024. Use previously unsampled dates in
   2025 (6, 13, 18, 23 and 28 each month). Require paired 13 and 16 UTC HRRR
   cycles and terrain by planning time for the early cycle. Missing cloud
   pixels fall back to forecast cover. Keep the day screen, hour, route shape
   and deadline unchanged across treatments. Generate two independent
   simulator seeds per accepted test date and pair them across pilots and
   distances. The 16 UTC grid only supplies labels or the hidden simulator.
2. Compare Horizon v1 with v2 on later-cycle index error and empirical 80%
   interval coverage. Use development dates for fitting, validation dates
   for uncertainty calibration and report error across all test dates.
   Reuse the 140 archived development flights to fit the v2 route model.
   Discount predicted convective potential by half the calibrated error
   radius. Select among 40, 60, 80 and 100 km with the v1 time and utility
   rules. Promote the planner only with higher km per offer and no loss on
   reserve or floor exits versus both v1 and fixed 60 km for both references.
3. At 60 km compare both reference pilots, a fixed 1x recurrent PPO,
   validation-selected recurrent PPO and the strategic PPO manager.
   Train with seeds 381000000, 382000000 and 383000000. Score checkpoints
   at 0.5x, 1x, 2x and 4x (1x = 131072 nominal simulator seconds). Select
   a single budget per recipe across seeds by validation finishes, reserve,
   lower deadline cost then smaller budget. Rank seeds at that budget
   the same way, with seed order breaking ties. Use all seeds on the primary
   panel. Use the median validation seed for confirmation, 24 new legacy
   starts and the fading panel. No test-based checkpoint decisions.
4. For feasibility, include a privileged future core map at 60 km on
   normal launches. On the first accepted date of each month fly two
   weather seeds with decaying lift at both 40 and 60 km, comparing the
   packaged pilots, both validation-selected representatives, the 1x
   representative and the privileged pilot. A success proves one feasible
   trajectory. A failure cannot establish impossibility. Never promote
   a privileged policy.
5. Require a strict primary improvement in mean finishes and continuous
   300 m reserve finishes over both packages and the fixed recurrent
   control, a positive lower bound for the paired date bootstrap of
   completion versus autonomous, and no loss on either count on
   confirmation, legacy or 60 km fading flights against the same three
   controls. For checkpoint selection separately compare the held-out
   recurrent result against 1x and the terminal 4x on primary tasks.
   Count physical floor exits, timeouts and
   paired cruise speed. Resample dates after averaging replicas and seeds.
   Keep all models for research only.
