# How to reproduce the thermal study

The [design](design.md) fixes the split and decision rule. All runs are simulator experiments. No
changes to the shared flight model or field guard are needed. Use the Windows checkout's Python environment
or an equivalent CUDA environment. Set the repository root on PYTHONPATH, set OMP, MKL and OpenBLAS to
one thread per worker, and set NUMBA_NUM_THREADS before starting a process. All scored batches contain
1,536 aircraft, with replacement from the queue. Preserve that batch size for comparisons. A different
batch shape can change individual trajectories.

## Inputs

Use [World's model card](../../../models/world/README.md) and the [sensing study](../sensing/README.md) for
local prerequisites. Four additional Core parents live under the ignored sensing results directory.
The runner checks all five against the prior study lock. The released pilot is seed 4.
Use the first six train volumes from the large-eddy library and all four validation volumes.
The HRRR day builder needs the four earlier local archives, numcodecs from the archive dependencies
and network access to the public HRRR Zarr bucket. The time series calibration requires the existing
local contest table. Real logs are used only for descriptive aggregates. Do not redistribute them.
Running calibration is independent of training and policy selection.

Use a fresh ignored output directory for a new experiment. The resumable launchers skip existing
complete CSVs. A run with changed inputs needs a separate output directory. A published lock must
remain immutable. The commands below describe the original sequence in a checkout without a lock.
The final report can be read directly without the local data.

## Commands

```powershell
$env:PYTHONPATH = '.;experiments'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '6'
New-Item -ItemType Directory -Force experiments/results/world/thermal
python experiments/world_thermal_weather.py --plan
python experiments/world_thermal_weather.py
python experiments/world_thermal_calibrate.py
python experiments/world_thermal_probe.py
python experiments/world_thermal_collect.py
python experiments/world_thermal_forks.py
python experiments/world_thermal_geometry.py
python experiments/world_thermal_student.py
python experiments/world_thermal.py core --panels normal rough16 stress les
python experiments/world_thermal.py camera short slow forecast
python experiments/world_thermal.py local lookahead --panels normal
python experiments/world_thermal.py student extra exit geometry
python experiments/world_thermal_report.py validation
$winner = (Get-Content -Raw docs/world/thermal/val.json | ConvertFrom-Json).finalist
python experiments/world_thermal.py $winner --panels stress les
python experiments/world_thermal_report.py freeze
python experiments/world_thermal_report.py verify
$arms = @('core', $winner)
if ($winner -eq 'student') { $arms += 'extra' }
python experiments/world_thermal.py @arms --confirm --panels normal rough16 stress les
python experiments/world_thermal_report.py confirmation
python experiments/world_thermal_media.py examples
python experiments/world_thermal_media.py plot
```

The archive builder refuses to overwrite a local archive. Skip it if the archive is already present.
For parallel scoring, run the same list with a common `--workers N` and a distinct zero-based
`--worker i` per process. Do not have two workers write the same panel. The lock pins the
source, selection report, earlier Core checkpoints, models used by the finalist and new weather.
The supporting CSVs and raw model outputs stay under ignored `experiments/results/world/thermal`.
Training with different software or hardware can yield different weights.

## What each comparison changes

* **Geometry.** The fixed Core finder remains active. Four radii (65, 95, 130 and 170 m) at
  nine positions around its centre give 36 training labels. Each label averages eight lift samples.
  A supervised network takes the finder's frozen embedding and displacement from the measured position.
  After 60 s of circling, compare the commanded bank with two alternatives ±0.11 radians, bounded by the existing
  limits. Interpolate lift at the implied radius and subtract declared turning sink and movement costs.
  Apply the chosen correction relative to Core. This approximates the eventual circle. Roll-in and the
  residual heading correction can change the path actually flown.
* **Departure.** Each climbing snapshot forks into unchanged Core, exit now, wait 30 or 60 seconds then exit,
  use the finder without the actor's offset for 30 seconds, or add 0.12 radians of bank for 30 seconds.
  A forced exit lasts one decision. All continue under Core for the remainder of four minutes with the same
  initial sky, instruments, history and random streams. The target values progress at 32 m per metre of height,
  scales height value by initial reserve, penalizes minima below 350 m and failures, and rewards finishes.
  A predicted advantage above 16 m equivalent can change the plan above 550 m indicated AGL.
  This local surrogate cannot establish the long-term value of a choice.
* **Student.** Predict whether a three-sample mean of simulated lift exceeds 1.6 m/s,
  the best such mean, maximum height loss, reaching the active turnpoint or finish,
  progress toward it and the relative value of waiting 30 s versus departing.
  The last label is masked outside established climbs. Only training uses hidden labels.
  Each estimator excludes the stream generated by the corresponding Core parent, but the five
  streams share training weather. R² measures out-of-stream fit, not geographical generalization.
  Widen the actor and critic by six inputs with zero initial weights in both arms. The control receives
  zeros and the student receives frozen predictions. Each receives 16 PPO updates of 64 steps
  in 1,024 environments, with the same reward, learning rate schedule and optimizer settings.
* **Camera.** A synthetic optical detector, not a trained image recognizer. It simulates visible
  condensation using the same thermal life cycle as the environment and a cloud growth proxy.
  It reports noisy angular sizes, bearings, elevations and apparent development in 15 sectors
  across 120 degrees. Occlusion, visibility limits and missed detections apply. Range is inferred
  from elevation and the forecast ceiling. The camera has 10 seconds of delivery latency. Standard
  cadence is 20 seconds with a 5 km range cap. Separately shorten the range to 2.5 km or slow
  updates to 60 seconds. The camera nudges Core's cruise heading and has no direct lift observations.
  It has no optical model for recorded large-eddy flows and returns a blank frame on those flights.
* **Routes.** Replan every 30 seconds in eligible cruise. The pilot forecast planner samples nine
  initial tracks and three continuations using the preflight cycle. The ineligible references use
  either current simulated vertical velocity along nine tracks to 4.8 km or predicted simulator
  lift with drift on two legs to 9.6 km. Both keep the same task pilot. They are imperfect search
  algorithms, and their difference confounds the horizon and timing of the lift information.
  The descriptive preflight subset requires usable weather two hours later and the next three
  hourly forecasts averaging wind below 9.5 m/s, depth at least 1,000 m and convective velocity
  at least 1.75 m/s. It cannot influence the main scores.
* **Calibration.** Observe 128 matched Florida spring starts in each of five blocks at three gust
  settings using the same conventional pilot and five-second tracker. Follow the previous study's
  track segmentation. The reported short-term variability is the median over tracks of the
  standard deviation of changes between adjacent five-second vertical speeds. It includes
  altitude measurement error, manoeuvring and thermals. The heading probe uses the simulator's
  one-second instrument update and matched still-air reference.

## Scoring

A finish with reserve requires at least 300 m AGL throughout. A cutoff near a field and a field miss
are separate simulator outcomes at 200 m. Neither simulates touchdown. Speed means task distance
divided by total time. Compare speed and circling on common finishes within each training seed
before averaging over seeds. The raw score tables also contain unpaired means over each pilot's
own finishes. The resampling code is shared with the prior sensing study. Intervals are paired
by training seed and region-day. Validation intervals do not adjust for choosing the winner.
The separate confirmation test evaluates one frozen choice. Repeated starts are correlated across
pilots and settings. They do not represent independent weather days.
