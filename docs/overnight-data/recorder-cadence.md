# Recorder cadence sensitivity

Each pair is the same flight evaluated at its original one-second cadence and after reducing it to approximately one position every eight seconds. Only flights retained at both cadences enter each row. Field rows use the high-resolution Nitra subset. Simulated rows use separately verified replays of identical policies, weather and courses.

| Cohort | Measure | Paired flights | One-second median | Eight-second median | Median paired change |
|---|---|---:|---:|---:|---:|
| Nitra 1 Hz logs | Circling share, % | 10 | 43.2 | 33.6 | -9.5 |
| Nitra 1 Hz logs | Revolution time, s | 10 | 27.3 | 28.9 | +1.2 |
| Nitra 1 Hz logs | Straight ground speed, km/h | 10 | 108.8 | 108.7 | -0.3 |
| Capped pilot | Circling share, % | 16 | 52.3 | 43.8 | -8.6 |
| Capped pilot | Revolution time, s | 16 | 25.8 | 27.1 | +0.9 |
| Capped pilot | Straight ground speed, km/h | 16 | 101.5 | 101.1 | -0.4 |
| Speed candidate | Circling share, % | 17 | 55.1 | 48.4 | -7.8 |
| Speed candidate | Revolution time, s | 17 | 26.5 | 27.6 | +0.7 |
| Speed candidate | Straight ground speed, km/h | 17 | 101.6 | 101.2 | -0.5 |
| Wind-trained candidate | Circling share, % | 10 | 60.7 | 51.5 | -9.0 |
| Wind-trained candidate | Revolution time, s | 10 | 26.1 | 27.8 | +1.4 |
| Wind-trained candidate | Straight ground speed, km/h | 10 | 104.4 | 104.0 | -0.4 |

The paired cadence filter retained 10 of the 11 high-resolution field logs, 16 of 58 eligible capped-pilot flights, 17 of 58 speed-candidate flights and 10 of 66 wind-candidate flights. Coarser positions can lose valid-motion time in turns. The paired differences apply to the retained subset.
