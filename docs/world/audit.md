# Simulator audit

Checks made on 15 December 2026 on the batched simulator in `soaring_rl/world/`, before training.
`tests/test_world.py` repeats them on made-up weather, so they run without the forecast download.

## What was checked

| Check | Result |
|---|---|
| Pilot inputs after scrambling the hidden state, hidden flight settings, sky and later forecast run | Unchanged, bit for bit |
| Same seed flown twice | Identical |
| Energy lost in still air against the polar, five gliders, 27 then 40 m/s | Within 2% |
| Turn radius, turn direction and sink in a 34 degree bank | Within 3% |
| Wind estimate from GPS and airspeed, starting at zero in a 7 m/s wind | Within 0.8 m/s after 2 minutes |
| Centring a drifting 3 m/s thermal met 110 m off centre | Over 80% of the best climb, core found within 60 m |
| Ground track in an 8 m/s crosswind | Within 0.03 rad |
| Map rays, bearings and core shifts | Point the right way |
| Shaping reward with no discount | Adds up to minus the starting value, however the flight ends |
| Large-eddy flow | No divergence beyond rounding |

## Faults found

| Fault | Measured effect |
|---|---|
| Compiled code was reused after `air.py` changed | Flights used the old sky, up to 6.3 m/s different. Results from that period were discarded |
| Cumulus filled the satellite picture after the thermal fit | 77% cover. Correlation with current lift was 0.05 to 0.2 |
| Thermals were cut off at grid edges | Lift jumped by up to 2.9 m/s within 2 m |
| Rising air was not balanced by sink | Average air rose at 4% of the thermal velocity scale at mid depth |

## Changed after the audit

- The satellite picture now has a navigation error of about 500 m, is 6 to 12 minutes old when it arrives, and
  is moved with the wind the glider measured rather than the true wind.
- The lift map now learns usable climb: rising air averaged over a 1 km cell after a circling glider's sink.
  The strongest point in a cell, its first target, could not be told apart between cells.
- The shared autopilot turns towards the best landing field before it slips out of reach. Without that, about 8% of
  flights ended away from any field.

## Known limits

- Clouds come from the same thermals that carry the lift. There are no separate passive clouds.
- Wind heights are treated as heights above ground. Over high ground, such as western Kansas, the lowest
  levels are therefore slightly wrong.
- About 2% of starts have almost no real lift, and 1% begin at or above the true top of the thermals. Both
  happen because the forecast was wrong, which a pilot would also face.
- "Timeout" includes leaving the 144 km square.
- Flat-land thermals only: no ridge lift, wave or sea breeze.
