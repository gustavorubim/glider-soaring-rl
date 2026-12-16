# Does the pilot use its inputs?

Written by `experiments/world_respond.py` for `pilot.pt`, from 10,240 recorded validation states.

![How the pilot responds to its inputs](behaviour.png)

## One change at a time

Everything else in the cockpit stays the same. L is the learned pilot, C the conventional one.

| Change | Soaring theory | Speed setting L (m/s) | Speed setting C (m/s) | Cruise speed L (km/h) | Starts a climb L (%) | Starts a climb C (%) | Leaves a climb L (%) | Leaves a climb C (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Forecast thermals 40% weaker → 40% stronger | + speed | 0.53 → 0.45 | 0.20 → 0.23 | 127 → 125 | 6.2 → 4.4 | 8.7 → 8.6 | 7.2 → 13.3 | 9.1 → 9.1 |
| Remembered climbs 0.5 → 3 m/s | + speed, − circling | 0.34 → 0.64 | 0.18 → 0.22 | 121 → 131 | 7.0 → 3.5 | 8.9 → 8.8 | 7.1 → 19.3 | 8.9 → 9.0 |
| Height 300 m lower → 300 m higher | + speed, − circling | 0.23 → 0.72 | 0.01 → 0.48 | 118 → 134 | 20.0 → 1.0 | 12.3 → 2.8 | 0.7 → 49.3 | 1.8 → 28.3 |
| Tailwind 8 m/s → headwind 8 m/s | 0 between climbs | 0.41 → 0.57 | 0.22 → 0.22 | 124 → 129 | 7.3 → 5.2 | 9.2 → 9.2 | 5.0 → 17.0 | 8.5 → 8.5 |
| Same, on final glide | + speed if height allows | 0.49 → 0.56 | 0.18 → 0.18 | 126 → 128 | 1.4 → 1.6 | 4.4 → 6.1 | 10.3 → 17.9 | 28.1 → 17.7 |
| Glider: ASK-21 → ASG 29 | + speed (mostly by the autopilot) | 0.45 → 0.51 | 0.21 → 0.21 | 107 → 139 | 7.4 → 4.3 | 8.9 → 8.4 | 5.6 → 16.7 | 8.8 → 10.0 |
| Time left: plenty (3×) → tight (1×) | + speed or no change | 0.48 → 0.40 | 0.21 → 0.21 | 126 → 123 | 5.3 → 4.8 | 8.7 → 8.7 | 9.9 → 11.7 | 9.1 → 9.1 |
| Landing fields everywhere → none near (below 600 m) | + circling | 0.12 → 0.34 | 0.03 → 0.03 | 111 → 118 | 10.2 → 22.7 | 1.8 → 1.2 | 5.5 → 3.2 | 23.1 → 36.5 |
| Best mapped lift 45° left → 45° right | heading moves right | 0.47 → 0.48 | 0.22 → 0.22 | 126 → 126 | 5.9 → 5.9 | 9.2 → 9.2 | 9.7 → 9.6 | 8.5 → 8.5 |

**Lift map.** Moving the best mapped lift from 45° left to 45° right of the route turns the learned pilot's heading from 2.2 → 2.3° and the conventional pilot's from -1.1 → 0.9° (positive is right).

Theory here is MacCready's: fly faster when you expect stronger climbs or have height to spare, and take weaker climbs when low. Between climbs, wind should not change the speed, because thermals drift with it. Climbing while a headwind carries you back does cost distance, so circling less then is sensible. The conventional pilot applies its tuned rules, which is why several of its answers do not move at all.

## What each input is worth

The same pilot, not retrained, with one group held at its training average over 4,096 paired flights. A group the pilot leans on hurts more here than it would if the pilot had been trained without it.

| Input held at average | Finish (%) | Points lost (95% interval) | Points lost with 300 m reserve |
|---|---:|---:|---:|
| nothing | 77.6 | | |
| flight | 0.6 | 77.0 (70.6 to 82.7) | 71.6 (65.1 to 77.6) |
| circle | 69.6 | 7.9 (6.5 to 9.5) | 10.1 (8.3 to 11.8) |
| task | 75.3 | 2.3 (1.2 to 3.4) | 2.0 (0.9 to 3.1) |
| glider | 76.6 | 1.0 (0.1 to 2.0) | 0.8 (-0.3 to 1.9) |
| map | 76.6 | 0.9 (0.0 to 1.9) | 0.9 (-0.3 to 2.1) |
| wind | 77.1 | 0.5 (-0.4 to 1.4) | 0.8 (-0.5 to 2.0) |
| forecast | 77.5 | 0.0 (-1.0 to 1.0) | 0.7 (-0.7 to 1.9) |
| memory | 77.9 | -0.3 (-1.4 to 0.7) | -0.5 (-1.6 to 0.6) |
| fields | 78.2 | -0.7 (-1.6 to 0.3) | -0.2 (-1.3 to 1.0) |

## Can a small computer run it?

Timed for one glider on one thread of a desktop CPU that was also training other pilots, so treat the times as upper limits for this machine. A Raspberry Pi was not tested.

| Part | Parameters | Time |
|---|---:|---:|
| Pilot network, every decision | 232,585 (909 kB, or 227 kB in 8 bits) | 0.18 ms |
| Building its inputs, every decision | | 0.01 ms |
| Lift map, every few minutes | 101,930 | 2.4 ms |

- With weights rounded to 8 bits, the pilot picks the same plan in 99.98% of states. Its speed setting moves by 0.002 m/s and its heading by 0.05° on average.
- With 8-bit integer arithmetic, the pilot picks the same plan in 99.64% of states. Its speed setting moves by 0.019 m/s and its heading by 0.37° on average.
- Rounding the lift map's weights to 8 bits moves its output by 4.4% of its normal spread.
- ONNX is not installed here, so export was not tested.
