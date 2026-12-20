# Does hidden position reach the autopilot?

Review of the common plant on December 18 flagged two calculations after instrument
delivery. At the end of each second the simulator marks a waypoint from physical
position. The same index steers the pilot. The field guard reads elevation at the
physical position, even though its terrain map is public. Either dependency could
change a command with identical GPS measurements.

## Falsification before any scored flight

On the unmodified simulator at `901eb70`, use two synthetic one-second records with
identical cockpit input. Hold all measurements fixed using a test double for the
motion and sensor update. Exercise the original refresh, mode, heading, speed, field
and turnpoint logic with the Python body of the Numba loop. Change hidden position
by two metres. Use a flat map and 499/501 m waypoint offsets, then a sloping public
map with a measured altitude near the field-diversion threshold and a fixed field.
The threshold case is deliberately constructed. Neither test can estimate prevalence.

The first command must match in the field case. After one measurement the second
command and displayed leg must match in the waypoint case. A changed command blocks
all policy comparisons on this revision. This check covers a shared controller.
It does not imply that an actor learned to exploit the effect.

## Correction if confirmed

Leave the physical 500 m cylinder, 3 km finish, ground clearance, aircraft and
rewards intact. Keep a separate physical leg index for scoring. Advance the displayed
leg using GPS only, and query the public elevation grid at measured coordinates.
Do not add a waypoint buffer or change diversion thresholds in this experiment.
Verify true-only and GPS-only cylinder crossings independently, mismatched completion
and reset, and a compiled smoke check with no scores. Re-run the input tests and
independently review the change. Keep the existing historical archive and checksums
intact. A change to the simulator requires new matched Core, Predictive and Confidence
reference flights before the detour screen. No independent dates or new checkpoint
selection during this audit.

## Evidence and correction

Both probes failed on `d5fa924`. The waypoint case changed the second bank command
from 0.75 radians to approximately zero. The field case changed the first speed
command from 37.37 to 25 m/s when one pilot diverted. These are sensitivity tests
with constructed edge cases, not estimates of typical flight effects.

The correction separates the two indices, keeps reward progress on the physical
index, and reads terrain from the static map at the GPS fix. The legacy adapter
mirrors its physical leg into the new scorer so its historical progress remains
defined. The 1 Hz input tests, independent scoring and display tests, compiled finish
and slot reset checks passed. Independent review checked the controller paths and
state allocation. The new Numba cache is distinct. The historical teacher collection
script uses displayed progress and must be reviewed before reusing it as a label
for physical turnpoint credit.

## Revised comparison design

Before the 40 detour batches, recompute 50 unique reference batches on this simulator.
Use ten Core (two atmospheric panels), twenty Predictive and twenty Confidence
(two weather × two optical settings), each with the same five parents, 4,096 validation
starts and 1,536 gliders. Record each configuration and output hash. No extra policy
variants. Verify identical task columns against history and report outcome changes
as simulator sensitivity only. Require full age-arm replay against the new references.
Never use historical scores in a comparison with corrected flights. Verify the
original 52-source lock with exactly two documented navigation replacements and
preserve every historical file receipt.
