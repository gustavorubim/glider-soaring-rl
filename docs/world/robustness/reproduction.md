# Reproducing the World follow-up

The [design](design.md) fixes the selection rules. The
[analysis](README.md) interprets the results. The charts can be rebuilt directly
from the checked-in CSV and JSON summaries with `python experiments/world_transfer_plot.py`.

## Inputs for flight simulation

Use the [World environment setup](../../../models/world/README.md), including the
local HRRR dependencies, CUDA-enabled PyTorch and the ten training LES volumes.
Set `PYTHONPATH` to `.;experiments` on Windows or `.:experiments` elsewhere.
Use one thread each for Torch, BLAS and OpenMP, and set `NUMBA_NUM_THREADS` for the available CPUs.
Run commands from the repository root. For numerical comparisons use the same software,
hardware and original checkpoints. Changing the simulator invalidates the file hashes.

The [starting manifest](../frozen.json) records five original World pilots and the
privileged reference. Only the selected parent (`models/world/pilot.pt`) and the lift
network are distributed with the original study. The full experiment requires the
original files at their recorded paths in `experiments/results/world/pilots`.
Retraining creates a different cohort. Use new manifests and a new results directory for it.
The runners check hashes and refuse to silently substitute similar weights.

## How the study ran

The following sequence documents the original run. Keep the published freeze and
scores intact. Use a separate checkout for replication. The downloader and freeze
commands create new files and intentionally refuse to overwrite existing ones.

```bash
python experiments/world_holdout.py
python experiments/world_transfer.py
python experiments/world_robustness.py sensors
python experiments/world_robustness.py validate --wait
python experiments/world_field_audit.py
python experiments/world_transfer_report.py val
```

The training script resumes only complete last updates with matching recipes.
The evaluation script verifies every existing CSV against its manifest before
skipping it. The validation report checks file identity and scenario pairing,
then prints a recipe and an optional sensor. The original study ran
`world_robustness.py freeze` once, using those values. For an exact repeat with
the original weights and weather, use the existing [lock](freeze.json) directly.

```bash
python experiments/world_robustness.py confirm
python experiments/world_transfer_report.py confirm
python experiments/world_transfer_plot.py
```

The extra PPO control on the 2022 tasks and the three further panels came after the
confirmation was opened. They use the same lock and need the control checkpoints.

```bash
python experiments/world_transfer_control.py fly
python experiments/world_transfer_control.py report
```

## Reading the outputs

* The [validation](val.json) and [confirmation](confirm.json) files contain
  point estimates followed by 95% percentile limits, and receipts with CSV,
  checkpoint and sensor identities. The CSVs with one row per flight stay
  in `experiments/results/world/transfer` alongside their individual manifests.
* Each scores table gives percentages of **all** starts and selected counts.
  `reserve` requires a finish without ever dipping below 300 m above ground.
  `field` and `no_field` are the simulator's outcomes at the 200 m cutoff.
  `override` counts flights with at least one forced diversion. A pilot may
  resume its task after the controller has changed a command.
* Paired tables report candidate minus reference in percentage points,
  except `speed` (km/h), `circle` (minutes) and `low` (metres).
  Those three use the mean per-flight difference on common finishes.
  `shared` counts common finishes. `gained` and `lost` count one-sided finishes.
  Condition tables group by the forecast at launch.
* For the five-seed comparisons each parent has equal weight. For each
  of 4,000 draws, resample training seeds and region-days independently with
  replacement, retaining all paired flights on the same sampled days for
  every seed. The instrument and conventional comparisons use a single pilot
  and therefore only quantify day variation. Validation intervals describe the
  tested alternatives and do not adjust for selection.
* `world_field_audit.py` replays four validation panels and verifies all
  outcomes, durations and override counts against the scored runs. It checks
  whether the nearest generated field passes the same range test as the
  field ranked first by estimated arrival height. This diagnostic changes
  neither the scoring rule nor the promotion criteria.

## Simulator changes relative to 9c41168

The old delayed cloud images used current conditions and extrapolated
backwards with the latest wind. Each new image uses the weather at acquisition
and the recorded integrated drift at that scan. Six five-minute slots cover both
images and the delivery lag. Before launch, displacement is extrapolated
using the initial drift. The first altimeter observation now has the same
static error as subsequent samples. The optional surveyed height check is a
synthetic observation with independent residual error. It gives the pilot no
access to true height in flight. Its benefit depends on the static bias model.

The student still gets the original cockpit vector. The teacher receives
the privileged map in a separate buffer during training only. Map refreshes
remain four minutes apart and decisions ten seconds apart. The official
scores use each pilot's greedy actions. For replays, `world_media.py flight`
now takes its cadence from the checkpoint and accepts `--scored` to require
the matching seed, scenario and flight statistics before writing a GIF.
To demonstrate the optional calibration on a separate validation seed with
only the packaged model and regular weather book, run

```bash
python experiments/world_media.py flight --pilot models/world/pilot.pt --seed 970000000 --split val --shift 1 --sensor ground --out ground-demo
```
