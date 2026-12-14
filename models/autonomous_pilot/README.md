# Autonomous ASK-21 pilot

Run a complete simulator flight from the repository root.

```sh
uv sync --dev
uv run python experiments/full_pilot_bench.py fly --level night:ordinary --sky changing --seed 139110000
```

The [frozen weights](model.zip) are the final update of the **basic** run. The actor and
critic started from the [eight-frame parent](../cloud_map_agent_fs8/) and learned for
another 1,507,328 transitions in shifted skies. The network receives simulated cockpit,
course and cloud observations. Each of the eight frames includes 63 active inputs and
25 zeroed calculation slots. Bank and target speed come directly from PPO through
final glide. The standard evaluators load this observation layout by default.

The loader checks the SHA-256 digest in [run.json](run.json), which also records the
input order, feature mask, parent, training seed and budget. Keep both files together.
Results are for the simulator only.

[Selection and benchmark results](../../docs/full-pilot/README.md) · [Watch flights](../../README.md#watch-the-pilots-fly)
