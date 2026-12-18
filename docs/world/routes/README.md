# When should a soaring pilot trust the clouds?

**Keep Core as the default and Predictive as the optional simulated camera pilot.**
Route PPO completed 75.06% of the independent tasks against Predictive's 74.99% and
Core's 74.26% on the primary score. Its advantage over Predictive was **+0.06 percentage
points** (paired 95% interval −0.30 to +0.39). Only three seeds improved. The
[predeclared rule](design.md) required a positive lower bound and four winning seeds
against each reference. Leave the five new checkpoints in the research outputs.

**Both pilots benefited from fresh, aligned cloud observations.** Mixing delay, missed
detections, displacement and outages erased the measured advantage over Core. The next
experiment should let the policy decline a route change based on the age of a detection,
coverage and agreement between predicted and subsequently measured lift. Hold the steering
gain fixed so we can isolate the value of deciding when to trust an observation.

![Paired completion changes from Core for both camera pilots](comparison.png)

## Independent test

The archive contains 96 previously unused 2019 HRRR dates. The simulator sampled 70 dates
across six regions for the 4,096 matched tasks. The primary score gives equal weight to
the first four rows. Each interval uses 4,000 paired resamples of training seeds and
region-days. Repeated flights on the same days share weather.

| Camera and gust setting | Core | Predictive | Route PPO |
|---|---:|---:|---:|
| Standard, normal | 76.86% | 78.33% | 78.18% |
| Standard, 1.6× | 71.65% | 73.32% | 73.64% |
| Mixed, normal | 76.86% | 76.80% | 76.97% |
| Mixed, 1.6× | 71.65% | 71.52% | 71.43% |
| Displaced, normal | 76.86% | 76.83% | 76.54% |
| Mixed, stress including 2.5× gusts | 27.08% | 26.85% | 26.99% |

| Completion difference in points, paired 95% interval | Standard | Mixed | Primary |
|---|---:|---:|---:|
| Predictive vs Core | +1.57 [+0.87, +2.28] | −0.10 [−0.59, +0.47] | +0.74 [+0.23, +1.26] |
| Route PPO vs Core | +1.66 [+1.04, +2.34] | −0.06 [−0.61, +0.55] | +0.80 [+0.29, +1.38] |
| Route PPO vs Predictive | +0.09 [−0.42, +0.62] | +0.04 [−0.47, +0.55] | +0.06 [−0.30, +0.39] |

* Switching the same pilot from standard to mixed cost Predictive 1.67 points (95%
  interval 0.99 to 2.37) and Route PPO 1.71 (1.17 to 2.29), averaged over the two gust levels.
  Under displacement alone both fell slightly below Core. The intervals include zero.
* Route PPO finished 4,593 primary comparisons that Predictive missed and missed 4,541
  that Predictive finished. That is 52 additional finishes in 81,920 paired outcomes.
  The seed differences in order 4, 1, 2, 3, 5 were +0.201, +0.073, 0.000, −0.073 and
  +0.116 points. Route PPO passed the remaining promotion checks.
* On common finishes with the standard camera in normal air, Predictive gained 0.70 km/h
  and circled 1.05 minutes less than Core. Route PPO gained 0.71 km/h and circled 0.99
  minutes less than Core. The direct Route PPO vs Predictive comparison was +0.04 km/h
  and +0.02 minutes. Each comparison has its own set of common finishes.

### How the primary flights ended

| Pilot | Finished | Finished with continuous 300 m reserve | Field at cutoff | No field | Timeout |
|---|---:|---:|---:|---:|---:|
| Core | 74.26% | 66.29% | 25.11% | 0.60% | 0.03% |
| Predictive | 74.99% | 67.20% | 24.38% | 0.57% | 0.05% |
| Route PPO | 75.06% | 67.38% | 24.37% | 0.52% | 0.05% |

Reserve finishes are a subset of all finishes. Field availability is a simulator check at
200 m above ground. Under mixed stress, no-field outcomes rose to 5.51%, 5.83% and 5.68%
respectively. None of these rates measures real-world landing risk.

### Completion by condition

These are descriptive means across the four primary settings. The final two rows regroup
the same tasks using the existing three-hour forecast screen. Weak and windy days remain
the hardest. The small cloud streets sample cannot establish a winner.

| Condition | Starts | Core | Predictive | Route PPO |
|---|---:|---:|---:|---:|
| Blue | 673 | 84.15% | 83.97% | 84.03% |
| Cumulus | 847 | 82.51% | 84.30% | 84.32% |
| Fading | 887 | 75.15% | 75.74% | 75.81% |
| High cloud | 246 | 74.67% | 75.39% | 75.53% |
| Cloud streets | 55 | 93.09% | 93.00% | 93.73% |
| Weak | 651 | 62.76% | 63.45% | 63.56% |
| Windy | 737 | 63.26% | 63.92% | 63.91% |
| Pass preflight screen | 1,639 | 84.54% | 85.35% | 85.41% |
| Outside screen | 2,457 | 67.40% | 68.08% | 68.15% |

## What changed

Core flies from the instruments and delayed weather feed. Predictive adds a simulated cloud
camera, predicts lift at arrival and uses a fixed rule to choose a track. Route PPO keeps
Core's thermal centring and low-altitude logic. During eligible cruise it scores **seven tracks
out to 4 km**. It learns from flight rewards, future lift along each candidate and how the
candidates rank against one another. It also changes the steering gain. The two camera pilots
therefore compare whole decision rules. This experiment cannot isolate the effect of ranking
from the effect of steering. Neither pilot sees the error setting or the lift labels in flight.

For each of five paired parents (4, 1, 2, 3, 5), we trained the last stage for 2,097,152 simulator
steps using 2023–24 weather. The five runs made 1,444,681 active route choices. We scored the final
update on 4,096 matched starts per setting. We ran 245,760 new validation flights and reused
81,920 hash-verified controls. We then locked the design, code, weights, archive and validation
scores and ran 307,200 independent flights. The camera-free pilot flies only once per gust
setting and seed. The same tasks and days recur across comparisons.

## Which camera errors matter?

Validation on 2025 days in normal air. Values are completion rates. Parentheses give the
change from that pilot's own standard camera in percentage points, with paired 95% intervals.
Core finished **80.10%** regardless of the optical setting.

| Simulated view | Predictive | Route PPO |
|---|---:|---:|
| Standard detector | 81.16% | 81.08% |
| Half the sectors hidden on average | 80.71% (−0.44 [−1.04, +0.12]) | 80.37% (−0.71 [−1.31, −0.13]) |
| 60 s extra delay | 80.34% (−0.82 [−1.38, −0.27]) | 79.85% (−1.24 [−1.90, −0.63]) |
| Scene displaced by 22 km | 79.88% (−1.27 [−1.90, −0.71]) | 79.88% (−1.21 [−1.97, −0.52]) |
| Mixed errors | 80.02% (−1.13 [−1.75, −0.55]) | 79.99% (−1.09 [−1.75, −0.48]) |

The standard detector already has misses, noise and latency. Mixed errors add missing sectors,
displaced observations, a minute of extra delay and two-minute outages. The aircraft and
weather are unchanged. The displaced scene preserves broad regional conditions. These are
sensitivity tests. Their frequencies and the cloud-to-lift relationship have no real-camera
calibration. Across the four primary validation settings, Route PPO finished 78.82% against
78.86% for Predictive and 78.09% for Core. Both comparisons passed the validation guardrails.

## What did the route policy learn?

On 19,585 eligible decisions along separate Core trajectories in training weather, both
models ranked the same candidate tracks. The table shows mean simulated vertical air speed
along each model's top track, averaging seeds equally. The last two columns give the Brier
score for predicting lift above 1 m/s across the candidate points. Lower Brier is better.

| View | Predictive (m/s) | Route PPO (m/s) | Predictive Brier | Route PPO Brier |
|---|---:|---:|---:|---:|
| Standard | +0.088 | +0.063 | 0.11815 | 0.11898 |
| Half hidden | +0.044 | +0.019 | 0.11548 | 0.11570 |
| Delayed | +0.009 | −0.001 | 0.11209 | 0.11193 |
| Displaced | +0.017 | −0.004 | 0.11736 | 0.11657 |
| Mixed | +0.014 | +0.010 | 0.11889 | 0.11874 |

The learned policy picked tracks with lower average lift in every setting. Even where
pointwise forecast errors fell slightly, the choices did not capture more lift in this
diagnostic. The calculation approximates lift along straight tracks. It omits the cost
of detours and the turns the pilot actually makes. The promotion decision uses task flights.

## Two decisions in flight

![Course and altitude for all three pilots on a blue day and in cloud streets](demo/paths.png)

* **[97 km in Georgia, blue day](demo/gain.gif)**. Predictive reached 200 m with no field in
  range at 32:48. Core and Route PPO finished. Core arrived first.
* **[78 km in Georgia, cloud streets](demo/loss.gif)**. Route PPO reached the field cutoff
  at 40:56. Core also stopped early. Predictive recovered from 282 m and finished.

Both animations show the camera pilots, with green lift visible to the viewer only. The
plots above also include Core. These are deliberately opposite outcomes in mixed errors
and 1.6× gusts from a separate 256-start pool, with seed 4. We looked for disagreements
near 125 km, skipped eight that changed in single-aircraft inference and verified each of
the six plotted flights against its standalone [score receipt](demo/cases.json).
The examples illustrate different decisions and are excluded from all reported rates.

## Audit trail

[Design](design.md) · [Reproduction and sensor model](reproduction.md) · [Training](training.json)
· [Weather](weather.json) · [Lock](freeze.json)

[Validation scores](val-scores.csv) · [Validation conditions](val-conditions.csv) · [Paired validation results](val.json)

[Independent scores](routes-scores.csv) · [Independent conditions](routes-conditions.csv) · [Paired decisions and checks](routes.json)

Retire the dates in `data/world/routes-2019.npz` from future confirmation studies.
