# Florida flight and weather archive

Phase 3 matched **478 flight logs and 1,084,736 retained GPS fixes** to
weather available under a simulated delivery schedule. Every retained position
had HRRR coverage and a quality-accepted GOES-East cloud classification. Weather
at an unvisited location and concentrated lift within a cloud remain uncertain.
The archive is a separate calibration study. The phase 1–2 policies never see
these flight records or weather fields.

![Ten days at Seminole Lake](archive.png)

## What was measured

The [SSA 2024](https://members.ssa.org/ContentFrames/ContestResultsDetailPublic.asp?display=results&id=2582)
and [SSA 2026](https://members.ssa.org/ContentFrames/ContestResultsDetailPublic.asp?display=results&id=2660)
Senior contest archives provided ten days near Seminole Lake, Florida. All
days come from March. Of 512 IGC entries, 24 exactly repeated a sampled track,
four lacked a consistent matching date and six failed the duration or sample
minimum. A flight log is not necessarily a unique pilot or aircraft. Different
recorders on the same aircraft could survive deduplication. Contest selection
and pilots' decisions bias what weather the archive covers.

| Split | Days | Flight logs | Fixes |
|---|---|---:|---:|
| Development | Mar 8, 12–15, 2024 and Mar 13, 15, 2026 | 340 | 734,054 |
| Validation | Mar 17, 2026 | 44 | 83,425 |
| Test | Mar 18 and 20, 2026 | 94 | 267,257 |

The split was fixed by day before joining weather. Copilots and gliders sharing
a day stay together. Two held-out days cannot establish geographic, seasonal or
pilot generalization. The test days were unusually clear along flown paths.
Treat the day as the independent weather unit. For future SFT, obtain explicit
training rights, add held-out pilots and regions, and separate launch, tow and
powered segments first. This archive alone is unsuitable as supervised labels
for bank, airspeed, cockpit advice or MacCready settings.

[Daily coverage](coverage.csv) · [Source and exclusion counts](flights.csv) ·
[Weather object ledger](weather.csv) · [Quality report](quality.json) ·
[Cloud motion diagnostics](motion.csv)

## Replay rules

- Parse valid IGC B records in chronological UTC at intervals of at least 5 s.
  Keep the first eligible point. Ignore invalid fixes, malformed records and
  backward times. Require a matching calendar date, a launch within 0.3° on
  each axis of 28.41° N, 81.84° W, at least 180 samples, at least 30 minutes
  recorded and a GNSS altitude span of at least 200 m. These are retrospective
  inclusion checks. Do not expose inclusion decisions or future fixes to a
  policy. The median retained interval is 5 s. There are 25 intervals above
  15 s. No interpolation of aircraft position or filtering of tow segments.
- Local files retain the recorder's GNSS altitude field (`alt_m`) separately
  from pressure altitude (`pressure_m`), in metres. Datum, offsets and missing
  pressure channels vary by recorder. Neither field is a calibrated AGL measure.
  Use terrain, a validated height reference and further outlier filtering before
  applying reserve calculations. Flight identifiers are hashes of dated samples.
- Use the **13 UTC forecast cycle** for all days, with no later revision or
  reanalysis. From the [NOAA HRRR archive](https://registry.opendata.aws/noaa-hrrr-pds/)
  use the [University of Utah Zarr layout](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/python_data_loading.html).
  Read the two fixed 150 × 150 model tiles at row 0 or 1, column 9. Use nearest
  3 km Lambert grid cells and linearly interpolate hourly leads from the same
  issued forecast. A forecast may be valid later than a decision. Its file,
  coordinates and schema must already be available. Mask unsupported leads
  and out-of-tile positions. The fixed cycle simplifies calibration and does
  not simulate switching to newer cycles during flight.
- Geographic wind components in m/s (`wind_e`, `wind_n`) use 925 hPa UGRD
  and VGRD rotated from Lambert grid axes. Both components must be present.
  This pressure-level vector is a background estimate. Other fields are
  boundary layer height in m (`pbl_m`), 2 m temperature in K (`temp_k`),
  2 m relative humidity and total cloud cover in percent (`rh_pct`,
  `cloud_pct`), and the surface sensible heat flux in W/m² (`heat_w_m2`).
  Forecast ages measure seconds since modeled receipt. `forecast_issue_unix`
  stores cycle time in UTC seconds. Keep a validity mask for every missing value.
- Use [NOAA GOES-East](https://registry.opendata.aws/noaa-goes/) CONUS ABI-L2-ACMC,
  G16 for March 2024 and G19 for March 2026. Select the first scan per UTC
  half-hour in 15–23 UTC. Store scan completion and creation times. Use the last
  completed, delivered image up to 45 minutes old. Require DQF zero and valid
  binary cloud mask. No temporal interpolation. Project coordinates into the
  satellite scan grid using file-specific viewing geometry. Cloudy includes
  probably cloudy. Clear includes probably clear.
- Model availability from the latest applicable S3 Last-Modified, cycle, scan
  completion and product creation timestamps, plus 60 s transport. This is a
  proxy for delivery. No pilot receipt times were measured. A missing
  publication bound fails ingestion. Local download timestamps are audit
  information and never substitute for original release. The [ledger](weather.csv)
  contains the source URLs, hashes, sizes, download, file and estimated receipt
  times. The underlying HRRR clock and coordinate objects are included.
- `goes_scan_age_s` and `goes_delivery_age_s` explicitly distinguish age since
  scan end from age since receipt. Median scan age was 17.4 minutes. The 5th and
  95th percentiles were 3.8 and 30.8 minutes. An image can be available and
  still be stale for thermal decisions. `goes_change` compares the mask with
  the preceding available frame at the same position. `goes_cloud_1500m`
  is a parallax sensitivity check. Assuming cloud at 1,500 m instead of at the
  surface changed 5.43% of paired samples. Actual cloud-top height is unknown.

## Cloud motion

Estimate one regional translation per consecutive delivered scan pair on a
north-up 240 km square at 2 km spacing around Seminole Lake, at a hypothetical
1,500 m cloud height. Match the old central mask within ±28 km of the new one.
Reject missing pixels, nearly uniform masks (standard deviation below 0.18),
boundary optima and normalized correlation below 0.45. Return eastward and
northward velocity in m/s only after the later scan becomes available.
**47 of 150 pairs** passed these heuristic checks. The remainder have blank
motion fields. This exploratory signal reflects large-scale cloud texture,
can include formation and decay, and is unvalidated as a motion estimate.
No policy or thermal simulator receives it automatically.

## Reproduce

Run from the repository root. The weather processors use two optional packages
outside the base training environment. This example installs them in local
ignored storage and leaves the training environment unchanged.

```powershell
uv sync --dev
uv pip install --python .venv/Scripts/python.exe --target experiments/results/flight-archive/deps --no-deps numcodecs==0.16.3 pyproj==3.7.2
$env:PYTHONPATH = "$PWD\experiments\results\flight-archive\deps"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MPLCONFIGDIR = "$PWD\experiments\results\flight-archive\mpl"
.\.venv\Scripts\python.exe experiments/flight_archive.py --download
.\.venv\Scripts\python.exe experiments/flight_archive_weather.py --days 20240308
.\.venv\Scripts\python.exe experiments/flight_archive_weather.py
.\.venv\Scripts\python.exe experiments/flight_archive.py --weather
.\.venv\Scripts\python.exe experiments/flight_archive_report.py
.\.venv\Scripts\python.exe -m pytest tests/test_flight_archive.py -q
```

The first weather day used about 58 MB. Total compressed inputs were about
163 MB of flight archives and 680 MB of weather products, excluding the S3
directory listings. Allow additional space for expanded CSVs. The last three
commands work from a complete local cache without network access. Archive
changes invalidate matching object identities. Use a new study directory and
review provenance if the archive changes.

Under ignored `experiments/results/flight-archive/`, `tracks.csv` contains
the unjoined samples, `fixes.csv` contains the joined weather, and `launch.csv`
is a fixed-location series hourly at 15–22 UTC. That location and the
weather tiles are independent of any particular glider's route. Missing
launch snapshots remain blank until the chosen forecast is delivered.

The public archive contains personal information. Keep raw downloads and
point-level data local. Only aggregates, regional weather diagnostics and
provenance are tracked. Access for this aggregate research does not imply
permission to redistribute tracks or use them for policy training. The
weather summaries are derived from NOAA data. No NOAA or SSA endorsement
is implied.
