# Running the five follow-up studies

The [design](design.md) specifies the preselected comparisons and promotion test.
Use the [World setup](../../../models/world/README.md) with CUDA-enabled PyTorch,
the 2023–26 HRRR book, the NOAA downloader dependencies and the ten training LES
volumes. Set `PYTHONPATH` to `.;experiments` on Windows or `.:experiments`
elsewhere. Run from the repo root with one Torch thread per worker.

## Which files are needed?

For charts, the checked-in scorecards and Matplotlib suffice. Run
`python experiments/world_frontier_plot.py`.

The complete study also needs the original five [wider checkpoints](../robustness/freeze.json).
The packaged `models/world/wide.pt` supplies parent 4. The other parents are
local under `experiments/results/world/pilots`. The earlier
[continuation instructions](../robustness/reproduction.md) describe their
provenance. A retraining creates a new cohort. Results and intermediate
checkpoints from this study live under `experiments/results/world/frontier`
and `experiments/results/world/pilots/frontier-*`. Keep the raw data out of Git.
Do not reuse stale collections or partial runs with a new design.

`models/world/no-map.pt` is the locked `blind-4` pilot with one training note changed, a folder path from the
training computer. [published.json](published.json) lists both file digests and the digest of the unchanged network.

## Sequence

These commands document the run. Keep the checked-in freeze immutable.
The HRRR downloader and freeze step require new destinations. A new study
needs its own output directory and unused weather. Use the existing freeze
only for verification with exactly the same files. Do not edit simulation
or training sources while runs are active.

```bash
python experiments/world_frontier_weather.py
python experiments/world_frontier_map.py fit
python experiments/world_frontier_train.py
python experiments/world_frontier_flights.py val --group policies --wait
python experiments/world_frontier_flights.py val --group diag
python experiments/world_frontier_rough.py
python experiments/world_frontier_report.py val
python experiments/world_frontier_flights.py freeze
python experiments/world_frontier_flights.py frontier
python experiments/world_frontier_map.py confirm
python experiments/world_frontier_report.py frontier
python experiments/world_frontier_media.py modes
python experiments/world_frontier_media.py demo
python experiments/world_frontier_batch.py
python experiments/world_frontier_plot.py
```

The turbulence and large-eddy follow-up came after the confirmation was opened:

```bash
python experiments/world_frontier_followup.py fly
python experiments/world_frontier_followup.py report
```

`--workers 2 --worker 0` and `--workers 2 --worker 1` partition the same
flight list for concurrent evaluation. Each flight is keyed by the task seed.
The runner checks the saved file, source, model, map and weather digests.
The report checks every seed, matched scenario and outcome before comparing.
Floating-point implementations can produce different long trajectories across
builds. Do not infer the pilot's exact decisions from an unmatched replay.

## Interpreting the files

* Validation uses 2025 forecasts with the prior launch filter. Confirmation
  uses [2021 HRRR forecasts](weather.json) in six new states. Each eligible
  hour requires two consecutive flyable forecast hours. These are simulated
  tasks using forecasts from real dates. The training set contains no 2021 days.
* Each `*-scores.csv` reports percentages of all starts unless indicated.
  `finish` requires completing the circuit, `reserve` also requires remaining
  at least 300 m above terrain throughout. `field`, `no_field` and `timeout`
  account for the other outcomes. `override` is the percentage of flights
  where the automatic diversion guard changed at least one command.
* `weak_stay_pct` and `useful_leave_pct` use eligible ten-second decisions as
  denominators. They describe requests from the policy, before any automatic
  override. They are conditional on the pilot reaching those states. Flight
  counts and the number of decisions give different weight to long climbs.
* `approach` and `nearest` count simulated arrivals among the `at_floor` flights.
  They use the ranked and nearest fields, respectively, copied at the 200 m
  cutoff. Wind, sink, speed, bank, turbulence and the same terrain grid continue
  to evolve. The target stays fixed, each branch copies its random stream,
  and the published score never changes. The approach ends within 250 m of
  the field, above 50 m AGL, within 180 s. The 6 km terrain grid does not
  resolve local obstacles. There is no runway alignment, flare or touchdown.
* `*-paired.csv` gives paired changes per training seed. Flight outcomes are
  percentage points. `speed` (km/h), `circle` (minutes) and `low` (metres)
  use common finishes only. `gained` and `lost` count one-sided finishes.
  `*-conditions.csv` stratifies flights by prelaunch forecast.
* `val.json` and `frontier.json` contain receipts plus point estimates
  and 95% percentile limits from 4,000 paired bootstrap draws. Each draw
  resamples both training seeds and region-days, keeping the same set of
  weather days across all pilots. The normal and stress arms share task
  seeds, so they are correlated. Validation intervals are exploratory.
* Each `*-map.json` reports Brier score, ten-bin expected calibration
  error and actual cell-average usable climb in the top 29 of 576 cells.
  Seed 0 is the existing map converted to probabilities with an empirical
  lookup table fitted to the first 4,096 training frames. Other seeds
  independently fit the joint forecast. Calibration describes this
  simulator's map label and does not estimate the probability of successfully centering a
  thermal. Map validation and confirmation each use 4,096 frames from
  1,024 conventional pilot slots, with time correlation between images.
* The turbulence analysis is exploratory. For the ordinary sky it compares
  roughness 2.5 with 1. For the stress sky it compares 2.5 with 1 after
  reversing the simulator's roughness multiplier. All other draws stay fixed.
* The separate historical audit used `python experiments/world_frontier_replay.py`.
  It restores the simulator package from Git at `14feda6` under ignored
  results, checks its byte hashes, and uses the original 2022 archive and
  scored CSVs. The published `first-mode.csv` comes from a repeat that matched every flight.
  The new audit compares first different flight modes on validation, not
  first different continuous controls. No outcome in either audit selects
  a pilot.
