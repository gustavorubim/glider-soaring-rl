# Can an onboard weather model find useful lift?

**Closed December 20, 2026.** See the [final decision and offline tools](README.md).
The text below is the original study plan.

Added December 18, before replay, to the [four-day programme](README.md). The priority is
a better pilot with ordinary instruments and internet weather. No camera or other aircraft's
position is required. This question gets the first optional experiment slots. Keep the
16-variant ceiling, the last 24 hours for confirmation and the [budget limits](protocol.md).

## One atmospheric model for the pilot and the agent

Build this as a separate onboard computation with two consumers. The RL agent reads compact
numbers for reachable tracks. A future flight display draws maps and route profiles from
the **same forecast, timestamp and uncertainty estimates**. Neither consumer can query
the simulator's atmosphere. Keep the core model usable without a camera or an internet
connection for every decision.

The [SkySight forecast parameter guide](https://static.skysight.io/Manual-en.pdf#page=24)
is a reference for the questions a soaring computer should answer. Develop independent
calculations from public weather feeds and onboard observations. SkySight's
[description of its ridge model](https://beta.skysight.io/news/100-metre-wind-and-ridge-forecast/)
illustrates the separate compute and terrain data required for detailed mountain flows.
Keep ridge, rotor and wave out of this flatland study.

### Three ranges and three kinds of computation

These are initial engineering budgets to benchmark, with distances measured from the
aircraft or along its declared route. Clip every request to the actual delivered coverage.

| Area | First calculation | Intended use |
|---|---|---|
| Task corridor, initially 50–150 km along course | Sample delivered weather at estimated times of arrival, compare departure times and plausible wind and climb scenarios | Route cross-section, expected speed, arrival distribution and potential distance before the day fades |
| Next 10–30 km | Recompute thermal potential, wind gradients, predicted cloud base and convergence as new data arrive | Choose the next promising corridor, compare upwind and downwind options |
| Nearest 0–10 km | Propagate a small ensemble of possible lift fields, update with recent instruments and satellite movement, sample at several heights and arrival times | Compare reachable climbs and decide whether a detour is worthwhile |

[NOAA describes HRRR](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/hrrr.php)
as a 3 km model with hourly cycles over the contiguous US. The [current World reader](../../../soaring_rl/world/hrrr.py)
averages into 6 km cells over a 144 km square. The local Florida replay uses native 3 km
forecast samples. For long legs, request adjacent tiles when available or mark the uncovered
section unknown. A later cycle is usable only after modeled publication and receipt.

### Candidate layers

| Layer | Independent calculation | Evidence needed before use |
|---|---|---|
| Surface heating and thermal potential | Reuse the [World convective velocity scale](../../../soaring_rl/world/fleet.py) from sensible heat flux, air temperature and mixing depth. Estimate achievable climb after the glider's turning sink. | Check observed net climb separately from air motion. The [BLIPMAP parameter notes](https://www.soarcsa.org/uploads/file/ops-and-training/BLIPMAP%20Parameter%20Information.pdf#page=1) explain this distinction. |
| Thermal depth and usable top | Predict how climb changes with height. Estimate the highest level with sufficient expected net climb for the selected polar. | Check by altitude band. Mark mixing depth as a proxy when vertical evidence is absent. Keep AGL and MSL distinct. |
| Cumulus likelihood, base and cloud depth | Compare estimated condensation level with mixing depth. Add time-stamped cloud cover, growth and shadow cues where available. | Check against delivered satellite sequences and later observed outcomes. Leave overdevelopment unavailable without sufficient moisture and stability profiles. |
| Wind, shear and lift organization | Rotate wind into geographic axes, compare layers, estimate drift and compute horizontal convergence from spatial wind gradients. | Test sensitivity to grid spacing and missing levels. Require valid height coordinates. Treat convergence and cloud streets as hypotheses until verified. |
| Thermal chance and strength at arrival | Forecast an encounter probability, expected net climb conditional on a hit, sink exposure and uncertainty at the glider's projected altitude. | Check calibration, displacement controls and performance with stale or absent observations. |
| Cross-country speed and remaining distance | Combine the aircraft polar, attainable climbs, wind and the remaining soaring window. Simulate alternative headings, speeds and start times with the same ensemble. | Benchmark against conventional speed-to-fly and direct routing. Keep measured progress separate from potential distance. |

### A local simulation worth testing

Start with the deterministic layers above. Then test a reduced-order simulation over
the neighbourhood. Initialize approximately 16 plausible fields from the latest available
forecast, varying boundary-layer depth, cloud-to-lift offset, wind, thermal lifetime and
sensor uncertainty. Advect, grow and decay the fields. Update their weights when the
glider measures lift or sink, with weaker influence for distant, old or vertically
separated observations. Keep the uncertainty wide outside measured areas. Compare
against simple persistence and interpolation at identical resolution. A cheaper model
wins a tie.

Run weather ingestion asynchronously. Refresh the local forecast on new observations
and cache the latest valid result for each 10-second decision. Time the CPU-only path,
record memory use and 95th-percentile latency, and test a missed update. Target less than
one second to refresh locally. Reduce the ensemble or resolution if needed. Offline
large-eddy simulations can supply stress cases, never live future weather for the pilot.

### Future pilot display

1. **Moving map** with a range selector, wind arrows, reachable lift probability and
   expected net climb. Fade weak evidence, hatch missing areas and show the scan age.
2. **Route profile** with distance and ETA, forecast usable top, cloud base, projected
   height and the uncertainty band. Show the heights against a named reference datum.
3. **Replay** with a time slider for the prediction as it was issued. Reveal subsequently
   observed climbs in a separate layer only after the forecast has been frozen. Keep
   observed and unvisited areas visually distinct.

First produce offline plots and a versioned forecast object containing coordinates,
height reference, issue, receipt and valid times, source resolution, missing masks,
predictions and uncertainty. A live XCSoar display is a later project.

## Forecast experiments for this window

**Minimum deliverable by December 23** · A reproducible weather-only baseline, an
advection comparison, an offline forecast map and an aggregate replay scorecard with
coverage and failure cases. Test the local observation correction next. The ensemble
and PPO integration depend on forecast skill and available compute. The full task
planner, extra profile feeds and live display belong to follow-on work.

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
