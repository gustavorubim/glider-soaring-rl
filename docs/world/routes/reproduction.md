# Route ranking study methods

The [design](design.md) was written before the validation flights. This is simulator research.
Use the [World setup](../../../models/world/README.md) and the [visual forecast prerequisites](../visual/reproduction.md).
The training and evaluation runners use CUDA. The original runs used an RTX 4070 and one torch
thread per worker. Preserve the 1,536-aircraft evaluation batch size. A different device or batch
shape can change individual trajectories.

## Inputs and commands

The published seed is 4. The other four Core and Predictive parents live under the ignored sensing
and visual study directories. Reuse their exact weights and the earlier 20 validation files, checked
against the visual study lock and receipts. For the prior experiment's exact environment use
commit `991b84b`. The new code leaves aircraft dynamics, thermal formation and instrument definitions
unchanged. All raw training outputs and per-flight scores stay under `experiments/results/world/routes`.
The scorecards, diagnostics, locks and six standalone simulator receipts can be read without local data.

The downloader checks all six earlier archives for date overlap. It needs the archive dependencies
and access to the public HRRR Zarr bucket. The six locations are the preceding visual study's.
Use a new output directory for changed inputs. The launchers resume completed files. The archive
builder and freeze step refuse to overwrite existing results. These are the serial equivalents of
the original sequence in a fresh research checkout. The published lock is for verification.

```powershell
$env:PYTHONPATH = '.;experiments'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '4'
New-Item -ItemType Directory -Force experiments/results/world/routes
python experiments/world_routes_weather.py
python experiments/world_routes.py predict
python experiments/world_routes_train.py
python experiments/world_routes.py rank
python experiments/world_routes_report.py validation
python experiments/world_routes_report.py freeze
python experiments/world_routes_report.py verify
python experiments/world_routes.py core predict rank --confirm
python experiments/world_routes_report.py confirmation
python experiments/world_routes_media.py examples
python experiments/world_routes_media.py comparison
```

For parallel training and scoring, assign each process a distinct zero-based `--worker` and
a common `--workers` count. The job order is round-robin within a command. Each scoring worker
verifies the lock before it loads the confirmation weather. The primary test includes the usual
and mixed views at both normal and 1.6× gust amplitude. At each setting both visual pilots
fly the same starts. Core uses no optical input, so all views at one gust level share its outcomes.
The summary CSVs repeat those Core rows for convenient comparisons. Count the unique jobs in
the receipts for actual simulation totals.

## What the camera sees

The same 5 km, 120° detector provides up to 15 angular detections every 20 seconds. It already
includes errors, missed detections, occlusion and a ten-second delivery delay. A delivered frame is
normally 10 or 20 seconds old. Flight and sensor random streams remain separate.

* **Sparse** independently hides half the angular sectors in expectation at each exposure.
* **Stale** queues three extra exposures. The pilot receives the original capture pose and the
  correct 70 or 80 second age. Dead reckoning uses GPS displacement and estimated wind.
* **Displaced** renders the field with its drift coordinates shifted by 18.347 km east and
  12.391 km south in a private rendering copy. Local cloud ceiling, visibility and regional
  weather remain shared. A displaced cue can coincide with useful lift by chance.
* **Mixed** draws each sector from the displaced scene with probability 0.5 and independently
  hides half the sectors in expectation. A 4% chance per eligible exposure starts a six-exposure
  outage. The three-exposure delay applies to all mixed frames. No reliability flag reaches the actor.
* **Mixed stress** applies the mixed camera to the existing stress simulator, including 2.5× gusts.
  A blackout check uses identical Core and route policy decisions in a controlled test.

These manipulations test the optical channel alone. The pre-existing delayed satellite lift map
and forecast remain available. A clean view still contains the detector's usual errors. These
settings do not estimate real camera failure rates.

## Learning to rank

Continue the five trained Core and Predictive pairs. Freeze Core, its centre finder and the Core
critic. At eligible cruise decisions with detections, compute Predictive's 23 point features at eight
distances (500 to 4,000 m) along each of seven tracks (−0.48 to +0.48 rad). The point network
starts at the paired Predictive weights. Its two outputs estimate vertical velocity and the
probability of exceeding 1 m/s.

For each track use the same initial score as Predictive. Combine expected lift and 1.5 times
the exceedance probability, average over the eight points, add 0.45 times the peak, and subtract
penalties for detour and deviation from Core. A shared 48-unit layer learns a correction from
point estimates, angular offsets, detection age, Core's proposed track and instrument context.
The last layer starts at zero. Divide by 0.14 for the categorical logits. Training samples a bin.
Scoring selects its argmax. The nearest bin to Core means hold course. Otherwise apply 70% of
the difference clipped to ±0.36 rad. Predictive uses a continuous score-gap-dependent steering
gain, so the flight comparison changes both ranking and how the choice is executed.

Use 32 updates of 64 ten-second steps on 1,024 gliders per seed. The final checkpoint is scored.
The training mix uses the Core sequence of simulator shifts (0, 0.5, 1, 0.5). Camera modes vary
by flight with approximate weights 40% standard, 30% mixed and 10% each sparse, stale and
displaced. Training examples use the generated atmosphere. No local optical scene is available
for recorded large-eddy flows. The World reward is explicitly specified and recorded in
[training.json](training.json). GAE uses the frozen value function on every step, resets at
terminal transitions and normalizes advantages only over eligible choices. PPO uses clipping 0.2,
entropy weight 0.002, four epochs, 1,024-sample minibatches, a 0.03 KL stop and a learning rate
decaying linearly from 0.00025. Two auxiliary losses train the same policy.

* Weight 0.10 multiplies lift squared error plus binary cross-entropy on usable lift.
* Weight 0.045 multiplies the cross-entropy of the seven choices against a soft ranking of
  simulated track utility at temperature 0.65. The target uses the same costs, sampled future
  lift and the actual simulated exceedance indicator.

The future samples use the prior study's counterfactual approximation, with a fixed glide sink
and advected weather at estimated arrival time. They are training labels only. A separate audit
uses fresh Core trajectories in training weather to compare both networks on identical candidate
tracks, without steering. It measures ranking and pointwise forecast quality. The full-flight
scores measure closed-loop task performance.

## Reading the scores

Mean speed and circling differences use common finishes within each matched training seed.
Per-pilot CSV means instead use all of that pilot's own finishes. The paired bootstrap resamples
region-days and training seeds with 4,000 draws. Compute a per-flight mean across the four primary
panels before resampling. This preserves their shared tasks. The subgroup breakdowns are descriptive.
The additional `camera` tables pair each pilot with its own standard view on the same tasks.
They use the same resampling method. This diagnostic was added during validation and has no
role in the promotion rule. There is no matched standard-camera stress panel.
A continuous reserve finish requires at least 300 m above ground throughout the task. The simulator
checks field availability at 200 m. These cutoffs do not simulate landing or certify safety.
