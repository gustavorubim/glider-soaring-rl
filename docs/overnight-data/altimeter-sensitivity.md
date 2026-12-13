# Sensitivity to indicated altitude

The physical starting states, weather, aircraft, waypoint scorer and true clearance were held fixed. A negative offset makes the cockpit indication lower than the real simulated altitude. Both the learned pilot and the common final-glide controller use this indication. All 240 zero-offset replays reproduced their reference endpoints, times, reserve exposure and waypoint counts.

| Pilot | Indicated offset, m | Finished / 80 | Landouts | Timeouts | Finishes always ≥300 m | Mean low seconds per launch |
|---|---:|---:|---:|---:|---:|---:|
| cap | -25 | 34 | 46 | 0 | 31 | 177.2 |
| cap | +0 | 38 | 42 | 0 | 34 | 132.7 |
| cap | +25 | 41 | 39 | 0 | 33 | 128.7 |
| control.s711.k375000 | -25 | 42 | 38 | 0 | 37 | 142.4 |
| control.s711.k375000 | +0 | 45 | 35 | 0 | 38 | 130.6 |
| control.s711.k375000 | +25 | 46 | 34 | 0 | 43 | 122.9 |
| windtrial_sonde_log_mix.s7601.k125000 | -25 | 39 | 41 | 0 | 31 | 185.9 |
| windtrial_sonde_log_mix.s7601.k125000 | +0 | 51 | 29 | 0 | 46 | 106.2 |
| windtrial_sonde_log_mix.s7601.k125000 | +25 | 47 | 32 | 1 | 40 | 122.1 |

These are development tasks and fixed calibration offsets. The sensitivity includes decisions by both the learned pilot and the glide controller. [Paired results](altimeter-sensitivity.json) · [All 720 flight records](altimeter-replays.csv)
