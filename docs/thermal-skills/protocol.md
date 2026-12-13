# Thermal skills study design

The frozen autonomous baseline is the basic PPO checkpoint at 6e44aa2. It retains sole
control of bank and target speed. No controller, reward, weather generator or aircraft
physics changes in this study. The observation variants fill previously unused slots
while preserving the first 63 cockpit and visual channels. Both input layers start
with zero weights on the 25 spare channels. Each initial actor must match the parent.

## Training

Five continuations each use seeds 141110000, 141120000 and 141130000. Each continuation
runs 32 complete PPO updates (262,144 steps), four environments with the shifted
currhard distribution, a fresh optimizer at 0.00001, gamma 0.995, six epochs and batches
of 256. Only the final update is eligible.

* Practice continues with the unchanged inputs.
* Acquisition estimates current netto and trend with the existing Kalman filter. It
  includes recent peak strength, age, persistence and the innovation.
* Centering uses 32 seconds of wind-corrected positions. A two-second lag approximation
  pairs measured lift with earlier fixes. Lift above 0.6 m/s supplies squared weights
  for a centroid. Its aircraft-relative displacement and difference from the current
  estimated turn centre, recent turn angle and climb history go to the network.
* Departure supplies estimated glide margins to the waypoint and finish, feasibility,
  recent and earlier mean climb, trend, expected climb, MacCready speed and outbound angle.
* Combined supplies all three groups.

## Decisions before scoring

Evaluate all 15 final checkpoints and the frozen parent on the same 24 validation flights
(two per family and weather panel, bases 142110000 and 143110000). Nominate the feature
recipe with lowest mean deadline cost over all seeds. Cost is elapsed time divided by
deadline on success and one on failure. Break ties by more reserve finishes then name.
Represent each recipe by its middle validation cost seed, breaking ties by seed number.
Freeze the nomination and hashes before any test scoring.

Compare all models on 120 new matched flights (ten per family, bases 144110000 and
145110000). Changing weather covers ordinary, sparse, windy, easy, multi-turnpoint and
long tasks. Shifted weather covers ordinary, sparse, windy, narrow, multi-turnpoint
and combined challenges. The existing launch sampler balances turnpoint counts.
Check launch fingerprints, physical finishes and the 300 m continuous reserve.
All flights count, even landouts and timeouts. Compare time and circling only on shared
finishes. Keep individual seed results. For 95% intervals resample the three training
seeds as clusters and matched launches within weather and family, retaining each course
across seeds. Use 6,000 draws. Repeated baselines do not add independent flights.

Only the nominee can replace the autonomous baseline. Require lower 95% bounds above
−2 percentage points for both completion and reserve completion in both weather panels,
and lower mean paired elapsed ratio and circling time in both. Require lower overall
deadline cost than practice as well as the parent, and no overall finish or reserve
count regression by the representative checkpoint against the parent. Other arms are
exploratory. Three fine-tuning seeds from one parent do not measure variation across
independent original trainings.

## Diagnostic definitions

Use the benchmark definition of circling, same-direction runs of bank at least 15°
covering at least 270°. Reconstruct these runs from 1 Hz flight logs and verify their
sum against the independent audit. Energy height is altitude plus airspeed squared
divided by twice gravity. Only the offline scorer knows the simulated lift.

* Acquisition opportunities start at the first of four consecutive seconds of at least
  1.5 m/s thermal lift below 1,100 m, with no circling in the preceding 20 seconds.
  Count at most one per 60 seconds. Capture requires 12 seconds of circling and 15 m
  net energy gain within the following 60-second window. Use available time at flight end.
* Centering quality uses mean encountered lift and net energy gain per second of
  circling, including sinking turns. These are proxies for core use, not geometric errors.
* Consider departures from turns that gained at least 20 m of energy and have 60 seconds
  of follow-up. Count weak exits when the last 15 seconds gain no energy, and quick
  returns when another qualifying circle begins in the next minute. Also measure task
  progress over that minute. No single exit metric establishes optimal timing.

Pool counts and seconds within each recipe for descriptive rates. Pilots choose
different paths, so they can encounter different opportunities on the same launch.
Show the denominator alongside each conditional result.
