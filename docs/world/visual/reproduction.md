# Reproducing the visual forecast study

Start at the visual forecast study commit. Read the [design](design.md) for the selection rule and
the [previous setup](../thermal/reproduction.md) for local prerequisites. The shared simulator
changed. Use commit `aa47cb8` to rebuild the **previous** thermal comparison and its validation
CSVs. Their hashes must match the earlier receipts to measure the change against the old physics.

The source checkout includes seed 4 and its centre finder. The four other verified Core parents
are local sensing study artifacts. Training and confirmation also require the large-eddy library,
2023–24 training days, 2025 validation days, and the earlier HRRR archives to exclude used dates.
The forecast builder reads the public HRRR archive, using the same six sites as the preceding
study. Michigan on July 2 was missing, leaving 95 of the planned 96 site-days. Reuse an existing
archive only if its digest matches. The original builder refuses to overwrite one.

## Commands

Use a CUDA environment for the study runners. These commands show the serial equivalents.
For concurrent scoring, use a common `--workers N` and distinct `--worker 0` through
`--worker N-1`. A worker handles every Nth job. The fitting and training commands use the same
convention. Retain the scoring batch size of 1,536. Different hardware or batch shapes can
change a flight. After changing any inputs use a separate output directory. The scripts resume
existing files in the same directory. The original lock is immutable. Repeat selection and
freezing in a fresh study directory, keeping the published artifacts for comparison.

```powershell
$env:PYTHONPATH = '.;experiments'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '4'
New-Item -ItemType Directory -Force experiments/results/world/visual
python -m pytest -q tests/test_world_vario.py tests/test_world.py tests/test_world_visual.py
python experiments/world_visual_weather.py
python experiments/world_visual.py core camera
python experiments/world_visual_train.py
python experiments/world_visual_fit.py
python experiments/world_visual.py predict direct control
python experiments/world_visual_report.py validation
python experiments/world_visual_report.py freeze
python experiments/world_visual_report.py verify
$winner = (Get-Content -Raw docs/world/visual/val.json | ConvertFrom-Json).finalist
python experiments/world_visual.py core $winner --confirm --panels normal rough16 stress les
python experiments/world_visual.py camera --confirm
if ($winner -eq 'direct') { python experiments/world_visual.py control --confirm }
python experiments/world_visual_report.py confirmation
python experiments/world_visual_media.py instrument
python experiments/world_visual_media.py examples
python experiments/world_visual_media.py compare
```

## Instrument response

Heading is clockwise from north. At one-second intervals, project the change in east and
north gust components onto the mid-step heading, multiply by −0.5 times mid-step true airspeed
divided by gravity, then pass through the existing lag and noise. This retains the earlier
empirical amplitude. There is no new aircraft energy source. The horizontal gust transient only
affects the instrument. In the probe, a headwind increase of 1 m/s at 30 m/s gives a positive
15 / (g × (1 + lag)) m/s step above still air. Changing heading in a constant gust produces
no transient. This is a symmetry correction, with no new flight-log calibration.

## What each pilot knows

* **Core** retains the published cockpit, probabilistic lift map, learned centre finder and
  field guard. **Fixed camera** is the previous 5 km, 20-second rule on the corrected simulator.
* Both challengers use the same 15-sector, 120° optical simulator with missed detections and
  10-second latency. At exposure, store measured position and the forecast cloud ceiling minus
  indicated height. At delivery, infer range from elevation and compensate for measured aircraft
  displacement and estimated wind. Store no cloud identifiers or true positions. Empty frames
  clear old detections. Recorded large-eddy skies have no matched image.
* **Visual PPO** receives 30 extra inputs. Seven sectors relative to the next turnpoint each
  report angular size, apparent growth, estimated range and elevation of the largest visible
  detection. Two more features give age and signed lateral evidence. Empty sectors are zero.
  **Masked PPO** receives zeros in all 30 slots. Both start with zero weights on these inputs
  and otherwise identical actor, critic, return scale and optimizer. Only the critic has extra
  simulator information during PPO. A missing frame leaves the learned policy active.
* **Lift forecast** keeps the Core weights. In eligible cruise with detections it scores seven
  tracks from −0.48 to +0.48 radians, with eight samples per track spaced 500 m apart. Airspeed
  and estimated wind give arrival times. The network estimates vertical velocity and the
  probability of exceeding 1 m/s using local forecast, measured flight state, the delayed lift map
  and relative cloud geometry. The highest score combines mean and peak expected benefit with
  penalties for detour and departure from Core's heading. Improvement over the nearest track
  controls the size of the steering change. With no detections the route rule leaves Core alone.

## Training and measurement

The forecast network has hidden widths 48 and 32. For each Core stream sample eligible cruise
states every third decision, up to 128 per sample, over 384 decisions in 1,024 environments.
Construct training labels by querying the evolving simulated air at the estimated arrival time,
with current thermal drift, the future weather at that point, 0.85 m/s assumed descent and
a 200 m floor. These approximate labels omit the pilot's actual future turns and gusts.
The labels never enter inference. Train for 12 epochs with squared error and binary cross-entropy.
Compare with a separately fitted network given zeros for the nine optical features. Both see
the same camera-eligible samples. Withhold training dates whose YYYYMMDD integer is divisible
by five from the fits. The predictor diagnostics reuse the training regions. These dates can
have been seen by the older Core weights.

PPO uses 32 updates of 64 decisions × 1,024 environments. Both continuations use the prior
Core mixture of shifts, 15% training large-eddy flows, identical reward settings, Adam at
4 × 10⁻⁵ decreasing linearly, four epochs and a 0.03 KL stop. The last checkpoint is scored.
The training stream seeds are paired at initialization. As actions differ, concurrent environments
can recycle in different orders. Evaluation instead pairs exact task starts and verifies the
scenario fields, including weather date, distance and glider.

A reserve finish stays at or above 300 m throughout. A field cutoff or miss at 200 m is a simulator
outcome. Speed is distance divided by elapsed flight time. Compute speed and circling changes on
common finishes within each seed. The raw CSV means use each arm's own finishes. Intervals use
4,000 paired draws over training seeds and region-days. Stress includes additional changes besides
2.5× gusts. The large-eddy volumes are a reused sensitivity set. All conclusions are for simulation.
