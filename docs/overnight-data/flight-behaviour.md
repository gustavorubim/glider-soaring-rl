# Recorded and simulated flight behaviour

The same GPS-track estimator was applied to the club-class recorder files and replays of the ranking pilots. The table gives medians of per-flight values. The primary field cohort logged at one-second intervals for at least 90% of valid in-window recording time, matching the native one-second simulation. The full, mixed-cadence field population appears separately. Simulated landouts and finishes both enter when the track qualifies.

| Cohort | Eligible / recorded | Circling, % | Revolution, s | Rising circles, m/s | Straight ground speed, km/h |
|---|---:|---:|---:|---:|---:|
| Nitra 1 Hz logs | 11/187 | 42.6 | 26.1 | 1.3 | 111.5 |
| Capped pilot | 58/80 | 54.1 | 23.9 | 0.6 | 100.6 |
| Speed candidate | 58/80 | 54.8 | 24.3 | 0.6 | 102.4 |
| Wind-trained candidate | 66/80 | 56.8 | 23.1 | 0.6 | 102.9 |
| Nitra club-class logs | 157/187 | 38.8 | 27.0 | 1.3 | 111.0 |

Recorder cadence materially changes the estimate. Thinning denser field records to approximately eight-second fixes changed median circling share by -12.7 percentage points in the 61 logs accepted both ways. Field and simulation cohorts still differ in aircraft, terrain and weather.

![Recorded and simulated flight behaviour](../media/overnight_general/flight-behaviour.png)

The organizer published six club-class day archives for the 2012 Pribina Cup in Nitra, Slovakia. The April 7 files all fell below the duration or horizontal-span criterion. The remaining qualifying logs span five days. Pilots can recur across days. Airframes, terrain, weather, launches and courses differ from the simulated ASK-21. These data describe a racing cohort. They provide no real-aircraft safety or task-completion rate for either policy. [Organizer archive](https://www.pribinacup.sk/2012/igc-files/) · [FAI recorder format](https://www.fai.org/sites/default/files/igc_specification_2024_with_al9_0.pdf)

Each track must include at least one hour of movement, span 15 km and cover at least 90% of its analysis window. The first ten and last five minutes are excluded. Valid segments are resampled every five seconds. Circling requires at least 270° of continuous same-direction ground-track change at 3°/s or more. Rising circles average at least 0.2 m/s. Straight segments change track at most 2°/s for at least 20 seconds. Recorded climb rates use pressure altitude where available, otherwise GNSS altitude. Simulated replay positions and geometric altitudes have no added logger noise. Ground speed includes wind. Bank angles and terrain elevations are absent from the recorder comparison.

The JSON includes 2°/s and 4°/s detector variants, day-level summaries, a native-cadence sensitivity, and a simulation-only subset of 47 identical tasks meeting the track filters for all three pilots. The duration and span filters were motivated by a larger study of soaring trajectories. Its phase detector differs from this one. [Study of recorded soaring flights](https://pmc.ncbi.nlm.nih.gov/articles/PMC13641945/) · [Numerical results, source URLs and archive hashes](flight-behaviour.json)

## Independent cross-country speed context

The French federation meteorology commission published an anonymized NetCoupe extract of 395,694 flights for further analysis. The following rows use the 382,321 records with French launch-country metadata, divided by optimized cross-country distance. The published speed uses that optimized distance and the whole recorded duration. The simulator scores declared waypoint courses. Weather, terrain and aircraft also differ. [FFVP commission data release and definitions](https://www.volavoile.net/topic/14587-analyse-des-vols-d%C3%A9pos%C3%A9s-sur-la-netcoupe-entre-2004-et-2022/)

| Optimized distance, km | Flights | Recorded cross-country speed, km/h (25th / median / 75th) |
|---|---:|---:|
| 50–<100 | 67,139 | 23.9 / 31.5 / 41.7 |
| 100–<150 | 53,935 | 33.5 / 41.0 / 50.1 |
| 150–<200 | 44,950 | 41.2 / 48.5 / 56.9 |
| 200–<300 | 71,066 | 49.3 / 56.3 / 64.2 |

[Matched one-second and eight-second recorder checks](recorder-cadence.md)
