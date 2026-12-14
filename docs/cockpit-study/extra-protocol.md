# Exploratory wind and stochastic control comparison

Added after the main validation selected visual, while its test was running.
Do not promote a model on this follow-up. Retain the main study protocol.
Run two more methods, with the same 3 seeds, PPO budget, parent, synthetic
visual cues, instrument schedule, validation and test courses. Initialize both
extensions with zero input weights for new channels. Compare with visual, each
other and the packaged baseline on paired physical outcomes.

* EKF estimates east and north wind and a multiplicative TAS scale from GPS
  velocity and airspeed. Use its wind in the glide calculation when ready,
  append uncertainty and innovation, and leave raw observations available.
  Retain the existing separate filtered netto and thermal centering.
* Stochastic adds an eight-scenario speed optimization every five seconds,
  resetting when the target or setting changes. Model joint horizontal wind
  uncertainty and two possible replacement-climb rates. Score each feasible
  integer speed from 20 through 34 m/s on mean time, average worst-quarter
  time and loss of the reserve. Append the preferred speed and diagnostics.

These are simulated observation features. No value replaces the learned
actions. The speed calculation approximates a single leg in still vertical
air with uncertain replacement climb. It is not a multi-leg contingency
planner. The scenario frequencies and filter covariance are model assumptions.
Test the estimator separately against known synthetic wind.
