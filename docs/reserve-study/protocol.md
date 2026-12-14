# Curriculum, weak lift and altitude reserve

## Training plan

Start every run from the autonomous PPO checkpoint at db73ea4. Use the original 63
active observations, eight-frame stack, full actor and critic weights, a fresh optimizer,
shifted skies and the existing aircraft. Bank and target speed always come from PPO.
Three seeds (151110000, 151120000, 151130000) each receive 32 complete PPO updates
per recipe, or 262,144 steps per training run. Use four environments, learning rate
0.00001, six epochs, batch size 256 and gamma 0.995. Score final weights only.

| Recipe | Training tasks | Extra reward |
|---|---|---|
| Practice | Parent's currhard sampler | None |
| Mixed | Draw one of the three stages uniformly at each reset | None |
| Staged | Progress through the three stages | None |
| Weak | Staged | Unproductive turning |
| Reserve | Staged | Height buffer |
| Joint | Staged | Both |

Select a stage only on reset. Staged runs begin in stage 1 and switch at the first
reset after each third of the step budget in each environment. Different flight lengths
change the realized mix. Mixed uses the same three distributions, with no ordering.
The contrast tests the sampling schedules, not a permutation of identical flights.

1. Easy, easy, ordinary, currhard. Use recovery starts on 35% of draws in expectation.
2. Ordinary, many turnpoints, sparse, windy, currhard. Use 20% recovery starts.
3. Ordinary, sparse, windy, combined, sparse curriculum, currhard. Use 10% recovery starts.

Choose uniformly within each list. Existing recovery starts launch at 525–875 m and,
when possible, place the aircraft near a thermal. The reset tag and thermal geometry
are hidden. Evaluation always uses normal launches.

## Rewards

The original capped energy potential, flight clock, task and terminal rewards remain
active. Apply the following terms only during training. Distances are metres above
flat simulator ground. These thresholds are experimental parameters.

* Weak turning costs up to 0.12 per second. Require at least 270° of net heading change
  in 30 seconds and at least 15° of bank now. Use the last 30 seconds of energy height
  (altitude plus airspeed squared divided by twice gravity). The penalty fades linearly
  from full at zero net climb to zero at 0.55 m/s. Independently scale from zero at
  550 m to full at 900 m, clipping both factors to [0, 1].
* The height buffer adds the change in a value of −80 × clip((700 − height)/550, 0, 1)².
  Descent into the buffer costs reward and recovering the same height returns that
  amount before discounting. Crossing below 300 m costs another 12 once per flight.
  The end-of-flight value is retained. This intentionally changes the objective.

## Qualification and promotion

Use the existing turnpoint-balanced sampler with six families per panel. Changing skies
cover ordinary, sparse, wind, easy, many and long. Shifted skies cover ordinary, sparse,
wind, narrow, many and combined. Use three launches per family for validation (bases
152110000 and 153110000) and ten for testing (154110000 and 155110000). Check fingerprints.
Fly all 18 models plus the frozen baseline. The scorekeeper sees the true aircraft state,
checks energy, time and cylinder crossings, and returns zero reward to the policies.

On validation, nominate the lowest mean deadline cost among the five treatments
(exclude baseline and practice). Finish cost is elapsed time divided by deadline.
A landout or timeout costs 1. Break ties by more finishes above the continuous
300 m reserve, then name. Within each recipe represent the middle cost seed, breaking
ties by seed. Freeze the hashes and nomination before testing. Report all models.

Apply the previous promotion rule. Require both weather panels to have lower paired
95% bounds above −2 points for finishes and reserve finishes, plus mean elapsed
ratio below one and mean circling difference below zero on shared successes in each
panel. Also require lower overall deadline cost than practice and baseline, and no
overall finish or reserve regression by the representative checkpoint. Only the
nominee can be recommended. Use 6,000 paired bootstrap draws resampling training
seeds and the common courses within each panel and family. Do not count the three
copies of a baseline launch as independent evidence.

## Diagnostics

Use all flights for time below 300 m, completion, reserve completion and cost. To
measure actual weak turns, sum seconds meeting the 30-second turn rule and climb below
0.55 m/s while at or above 900 m, per flight hour. Separately measure time in those
turns below 550 m. Group qualifying circling runs separated by at most 30 seconds.
At the first high weak signal within each group, measure how often the pilot ends
the group within 30 seconds. Only use signals with 60 seconds of follow-up. For
signals with 120 seconds of follow-up, measure subsequent course progress and how
often a 300 m breach occurs. Report how often flights that first drop below 550 m
recover to 700 m before termination. These conditional metrics depend on exposure,
weather and pilot choices. They do not determine promotion.
