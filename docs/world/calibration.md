# Do flights in the new world look like real ones?

Real contest logs from central Florida and simulated flights were cut into climbs and glides by the same
code, from 5-second positions only. The 2024 dates were used for tuning. The 2026 dates were a
check. Every number below is a median over many flights. No tracks, pilots or flight numbers are published.

| Measure | Logs 2024 | Logs 2026 | Large-eddy strength | Final sky |
|---|---:|---:|---:|---:|
| Net climb rate (m/s) | 1.30 | 1.07 | 0.95 | **1.18** |
| Climb rate / forecast w* | 0.58 | 0.50 | 0.43 | **0.53** |
| Time per climb (s) | 170 | 200 | 260 | **230** |
| Height gained (m) | 208 | 205 | 254 | **282** |
| Distance between climbs (km) | 7.5 | 5.8 | 7.1 | **7.6** |
| Glide airspeed (m/s) | 37.7 | 36.1 | 34.2 | **35.2** |
| Sink in glides (m/s) | 0.69 | 0.79 | 0.92 | **0.99** |
| Share of time circling | 39% | 50% | 53% | **50%** |
| Cross-country speed, first to last climb (km/h) | 69 | 51 | 50 | **55** |

The final sky uses `kw=2.2` and `active=0.70`, with everything else as fitted to the large-eddy skies. That is
about 40% stronger thermals, with 27% fewer of them alive at once. The product of strength and number
stays within 2% of the large-eddy fit, so the total rising air is almost unchanged.

Strength was chosen on an earlier version of the sky. These are the figures after the later changes to how
thermals last, wander and drift. Climb rate, distance between climbs, speed and time circling sit between or close to the
two years of logs. Climbs last 15 to 35% longer than in the logs and gain about 35% more height.

## What to keep in mind

- **The logs flatter the sky.** They come from contest pilots who pick the best thermals and share them in
  gaggles. The final sky therefore stays below the 2024 climb rate rather than matching it.
- **The simulated pilot is the tuned conventional one**, without a lift map. For each sky the best of four
  presets is measured, so a small part of each difference comes from the preset.
- **Glides sink too fast.** Real pilots lose 0.7 to 0.8 m/s between climbs and the simulated pilot
  1.0, while flying 1 to 2 m/s slower. Real pilots follow lines of lift, which this pilot does not.
- **Shallow and deep days.** In the logs the climb rate rises more with boundary-layer depth than with
  forecast w*. The simulator follows w*.
- The simulated flights use Florida spring days with forecast w* and depth close to the 2024 logs, but not
  the same dates.

Run it again with `experiments/world_calibrate.py`. All quartiles are in [calibration.json](calibration.json).
The log table it reads stays on the local machine.
