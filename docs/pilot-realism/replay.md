# Replay, weather and flight data

## One clocked interface

Proposed pipeline

```text
simulated sensors  ─┐
recorded packets   ─┼─> event log → as-of join → instrument estimates → policy
XCSoar read-only   ─┘       ↑                         ↓                  ↓
weather cache ──────────────┘                   trace and masks     plan + expiry
                                                               → display checks
```

A source event carries flight and source IDs, sequence, UTC sample time, UTC issue
time if relevant, first available time, local receive time, monotonic receipt
order, units, frame, vertical datum, value, uncertainty, quality and schema
version. Forecast events also have run, valid interval, grid, lead and revision.
Log source hashes and source rights separately. The internet is available by
default. A local policy should not block on network I/O.

At decision time t, consume only events received and released by t. Sensor
observations must be measured by t. A forecast for a later valid time is eligible
if delivered by t. Choose the latest eligible cycle **per variable** and interpolate
within that forecast. Never interpolate to a future observation or use a later
analysis to fill a gap. If publication time cannot be bounded, exclude the record
from the live-equivalent arm. For simulated delays retain the actual issue time
and add documented dissemination and transport delay. Track measured and simulated
delays independently. Keep frozen replays offline and reproducible.

Represent each feature with value, valid bit, age, source and uncertainty. Fit
normalizers on training days only. Mask before encoding. A known zero MC is
different from a missing setting. Expire held values by channel. Reset recurrent
state on clock discontinuity, aircraft or task change as appropriate. Record
the final vector, model digest, recommendation and display disposition at every tick.

## XCSoar boundary

Pin a build and device profile. The [XCSoar Lua reference](https://xcsoar.readthedocs.io/en/latest/lua.html)
lists blackboard sensor access, missing values, clocks and settings such as
`mc`, `bugs`, `wingload`, `ballast` and `qnh`. Probe each on replay. Treat
ground track, magnetic heading, true heading and airspeed as distinct. Convert
units and heading reference before computing wind. Preserve pressure, geometric,
MSL and terrain-relative heights separately.

Start with recorded device messages and a read-only timestamped settings export.
Test Lua logging on the pinned build. Use a separate receiver for supported
instrument messages if required. Import the declared task, observation zones,
polar and terrain revision explicitly. Do not infer a declared task from a
postflight optimized track. Verify what is measured versus synthesized. No
assumption that raw inertial data, HAWK internals, a complete route solver,
export sockets or a custom overlay are accessible from Lua. Prototype the
display alongside XCSoar during replay. Consider a native extension only after
measuring interface coverage, latency and licensing implications.

## Data acquisition in increasing cost order

1. Inventory local logs with owner permission. The historical [flight pipeline](../data-pipeline.md)
   expects `fl_weglide.sqlite`. This checkout has no root database or IGC logs
   at planning time. Historical model files do not establish data availability.
   Prefer paired IGC, raw telemetry, pilot settings, task and polar. Record each
   stream's cadence, gaps, airframe and available extensions. Pseudonymize pilot
   IDs. Keep sensitive tracks and credentials outside Git. Check the
   [WeGlide developer guide](https://docs.weglide.org/creators/developers.html)
   and [terms](https://docs.weglide.org/legal/api_terms_of_use.html) before bulk
   use. Individual keys have a documented 60 requests/day limit. Confirm training,
   retention and redistribution rights or use consented exports.
2. Try **ten distinct Florida flying days** around Seminole Lake and Zephyrhills
   spanning weak, windy, blue and cloud-marked days. Use these for pipeline
   development. Size the future untouched cohort after measuring coverage.
   Download only the relevant time, area, levels and variables. Include a spatial
   buffer for all plausible routes, independent of where the pilot actually went.
   Write a manifest with source URI, cycle, release evidence, retrieval time,
   checksum, bounding box, variable units, storage and missing coverage. Estimate
   storage and measured throughput on one day before scaling.
3. For live-equivalent US weather use [archived NOAA HRRR forecasts](https://registry.opendata.aws/noaa-hrrr-pds/)
   for winds aloft, boundary layer, temperature, moisture, cloud and surface flux
   where present. Its 3 km hourly grid supplies background conditions. Individual
   cores require a stochastic subgrid model. Add [GOES imagery](https://registry.opendata.aws/noaa-goes/)
   with scan completion, delivery time, viewing geometry, parallax and cloud
   motion. An image from above differs from the pilot's view. If the live
   source lacks an observable, train an explicit missing mode.
4. Reuse [the ERA5 download path](../../scripts/download_weather.py) and
   [Copernicus reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=download)
   for retrospective calibration, quality checks and a privileged diagnostic
   experiment only. Do not pass retrospective reanalysis or fitted future
   thermal centers to the live actor. For other regions verify forecast archives
   and terrain coverage independently before making transfer claims.
5. Add optional contemporaneous peer reports only with permission and known
   transmission delays. Exclude own future observations, tracks loaded after
   landing and future portions of other flights. Preserve low coverage as
   uncertainty. Freeze train, validation and test days before making map tiles.

## Fidelity over visual detail

Use weather to condition a distribution of possible atmospheres. Sample thermal
birth, lifetime, drift, height-dependent wind, tilt, core width, surrounding sink,
street organization, cloud association, blue thermals and sea-breeze convergence.
Keep actual lift hidden. Share common fields across policies. Model roll delay,
turn sink, mass, ballast, polar error, gust response, sensor lag and correlated
bias using matched telemetry. Compare residuals by aircraft and regime. An IGC
altitude trace alone cannot separate unknown sink from vertical air motion.

Fit on training days. On held-out days compare distributions and autocorrelations
of vario, inter-climb distance, climb duration, speed, turn radius, cloud hit rate
and height loss per kilometer. Score predicted encounter probabilities with Brier
score, reliability curves and coverage versus a seasonal reference. Evaluate
only areas with observed exposure. Preserve an independent instrumented subset
for calibration. Replay constrains the flown path only. Off-path interventions
must be evaluated over simulated ensembles, with uncertainty reported.
