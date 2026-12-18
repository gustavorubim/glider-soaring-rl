# Can an onboard weather model find useful lift?

Added December 18, before replay, to the [four-day programme](README.md). The priority is
a better pilot with ordinary instruments and internet weather. No camera or other aircraft's
position is required. This question gets the first optional experiment slots. Keep the
16-variant ceiling, the last 24 hours for confirmation and the [budget limits](protocol.md).

## What the computer should calculate

The [World lift map](../../../soaring_rl/world/lift.py) already estimates usable climb on
24 × 24 cells at 1 km spacing now and ten minutes ahead. Compare against this model, the
issued forecast alone and a persistence baseline. Add useful detail through observations.
A smaller display pixel by itself adds no information. The older ERA5 workflow is offline
and cannot supply a live observation.

1. At time t, accept forecast cycles and satellite frames only after modeled receipt.
   Resolve forecast validity at arrival time, keeping cycle, publication time, age and masks.
   Preserve the last received products through link loss, expire stale corrections and
   fall back to instruments when needed. Do not expose later analysis, weather labels,
   rendered thermal positions or the hidden simulator wind.
2. Make a local forecast out to about 10 km, with leads of 0, 2, 5 and 10 minutes.
   Advect past satellite cues with estimated wind. Correct the prior with the aircraft's
   own recent netto residuals, accounting for elapsed time, height difference and wind
   uncertainty. Start with a decaying kernel, then compare a small learned correction
   if the kernel adds skill. Test 500 m sampling against 1 km only where local observations
   support it. Do not claim a measured 500 m weather resolution.
3. Estimate the probability of a usable climb, conditional net climb and uncertainty
   along reachable tracks. In simulation predefine a usable encounter as sustained
   net gain of at least 0.5 m/s for 60 s in a standardized circling probe. Score branch
   probes as training or evaluation labels only. Report calibration, Brier score, top
   ranked reachable area, map age, coverage, inference latency and no-signal behaviour.
4. Compare the original map, weather-only update, update with onboard observations and
   a time-shifted or spatially displaced control. Test realistic latency, outages and
   wind errors. Forecast-only input from an issued cycle may look ahead. A later cycle
   may never appear early. Test newer in-flight cycles only with verifiable receipt times.
5. Expose compact track summaries at ETA to PPO only if the model improves prediction
   on held-out simulation dates over the existing map and displaced control. Include
   a masked equal-training control, Core and Predictive. No automatic waypoint change.
   Apply the same completion, reserve and field checks. Retain a useful forecast as a
   diagnostic even if the agent cannot turn it into better flights.

## First historical check

Use the existing [Florida archive](../../flight-archive/README.md) for an aggregate
evaluation of a fixed weather score, with no fitting on flight logs. Do not commit
raw tracks, flight keys, pilot identities or individual location markers. These dates
have already appeared in earlier work. This is an exploratory check, never a new
confirmation sample. There are no independent regions or verified pilot splits here.

* Freeze a simple baseline using a convective velocity scale from issued heat flux,
  boundary-layer height and temperature. Compare it with the same scale multiplied by
  a modest cloud term. For a 5-minute forecast, backtrack the target with the forecast
  wind to the last delivered GOES mask at an assumed 1,500 m projection height. Sample
  a small neighbourhood, downweight older scans and return to the baseline on missing
  data. Compare an equally filtered mask displaced 12 km east. A score is a ranking,
  not a calibrated probability or a predicted thermal centre.
* Score fixed UTC minute boundaries along recorded paths. At each location the forecast
  is reconstructed as it could have been **five minutes earlier**. Only then use the
  following minute of positions and GNSS heights to identify sustained circling climbs.
  Skip the first 20 and last 5 minutes of each log and windows with large gaps. These
  filters cannot identify all powered segments. Collapse adjacent climbs to onsets.
* Compare observed climb onsets with other visited, noncircling cruise samples on the
  same day within the same ten-minute bucket. Report tied ranks as half credit, day
  counts, per-day scores and equally weighted day means. An unvisited cell has no label.
  Neither a flown cruise segment nor a clear satellite pixel proves absence of lift.
  The heat map is generated independently of the paths on a fixed grid near Seminole
  Lake at 18:00 UTC on March 12, 2024 for 18:05. Overlay only aggregate evidence, if any.
* This archive uses a 13 UTC HRRR forecast and half-hourly satellite samples. It cannot
  test the value of frequent in-flight forecast revisions, true netto, precise thermal
  centring or whether a different course would have succeeded. A future extension needs
  rights-cleared logs split by time, region and pilot. Historical hotspots and live
  peer reports stay separate from the pilot until then.

## Place in the queue

Prepare the offline replay and controls at kickoff. On Dec 19 audit packet timing and
build the simulation forecast benchmark on `codex/dec23-atmosphere`. On Dec 20 compare
advection and local assimilation alongside the highest-priority flying skill. On Dec 21
test policy integration if warranted. Give this work priority over extra camera variants,
then optional combinations. On Dec 22 use only the locked nominees. Include a forecast
map, uncertainty and observed outcomes in the final report, including unsuccessful tests.
