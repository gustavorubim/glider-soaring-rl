# Retained PPO managers

[Autonomous PPO](../autonomous_pilot/) is the default pilot.
[Cockpit SAC](../cockpit_pilot/) is the recommended cockpit comparison.
This directory preserves the research controls from the [regional study](../../docs/altair/README.md).

| Manager | Training weather | Checkpoints by training seed |
|---|---|---|
| Mixed PPO | Seasonal, regional and synthetic | [381000000](mixed-381000000.zip) · [382000000](mixed-382000000.zip) · [383000000](mixed-383000000.zip) |
| Strategic PPO | Seasonal | [381000000](strategic-381000000.zip) · [382000000](strategic-382000000.zip) · [383000000](strategic-383000000.zip) |

The six files are the final checkpoints at a nominal budget of 524,288
simulator seconds per training run. Each manager chooses a route offset,
cloud preference and speed bias every 32 seconds. The [strategic wrapper](../../experiments/venture_train.py)
combines those choices with the frozen Autonomous pilot's one-second
commands. A manager cannot fly the aircraft on its own.

All three seeds contribute to each family's published score. Mixed
led the fixed 60 km panel, but its advantage over Strategic was uncertain.
Neither passed the promotion criteria. Selecting a seed by its test
finishes would bias future comparisons.

## Verification

From the repository root after `uv sync --dev`, run

```bash
uv run python experiments/verify_checkpoints.py
```

The verifier checks the [pre-scoring SHA-256 hashes](../../docs/altair/controls.json)
before loading any policy. It then replays weather seed 435000206 for all
eight checkpoints and checks the simulation fingerprints, outcome,
duration, minimum altitude and 300 m reserve flag against the
[archived recheck rows](../../docs/altair/controls.csv). No training outputs
or weather downloads are required.

[Training records](../../docs/stride/training.json) · [Paired results](../../docs/altair/paired.csv) · [Forecast-selected tasks](../../docs/altair/planning.csv)
