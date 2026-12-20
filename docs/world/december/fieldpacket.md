# Can a briefing preserve the timing and limits of each forecast?

Predeclared integration check on 4,096 existing validation plans. No flights,
new days, labels, policy inputs, fine tuning, navigation or scoring. Keep
the first declaration as the fixed example regardless of forecast quality.
Only its simulated plan, forecast and assumed clocks may be illustrated.
No actual tracks, pilot identifiers, model state or outcomes.

## Product boundary

Build a versioned JSON view from the 13 UTC first issue with simulated
availability at 15:59 UTC. Keep the same 21 scheduled positions as DayFade
at a nominal 75 km/h, capped by the task time limit. World uses local east
and north metres. Keep UTC date rollover, issue age, receipt age, release
bound, delivery time and distinct valid times. The receiver sees strictly
the delivered view. No upcoming arrival or field value while pending.
At ten minutes after scheduled launch, replay the same file with the
link down. Mask elapsed positions and preserve the original receipt.
Check a separate two-hour delay at both decisions, total loss and expiry.
This is a simulated cache replay with a fixed plan, without live updates.

Include trial net climb, its sensitivity scale, depth and ceiling above
ground, along-course wind at 10 m AGL and separately at 925 and 850 hPa,
local convective trend, low cloud, surface convergence and street diagnostics.
Pressure surfaces have unknown height and may intersect terrain. Missing
fields stay null. Distinguish missing climb from ancillary gaps, past ETA,
stale, edge, long lead, clipping by cause, and the sensitivity band crossing
0.5 m/s. Use the ClipAudit causes for net and uncertainty only. These
uncalibrated diagnostics cannot resolve thermals or estimate their encounter
probability. A sensitivity band is not a confidence interval.

## Validation

Match every DayFade moving profile, reproduce all ProfileView distributions
and all moving ClipAudit column counts. Require all 4,096 starts in every
scenario, and report counts over starts and forecast positions. Compare
cached and delayed views to the unchanged ETA values wherever delivered.
Check byte-identical repeated aggregates including a digest over every
packet. Test holes, grid edges, clocks, total loss, future receipt and
other-cycle contamination on synthetic data before dispatch. Fail closed
on source, clock, chronology, mask, count or receipt discrepancies. Keep
this as interface evidence only. No comparison of pilot outcomes.
