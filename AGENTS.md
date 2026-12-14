# Working on Glider Soaring RL

Start with the [README](README.md) for the current aircraft, agents and benchmark. The default
for `eval_model.py` and `eval_suite.py` is `autonomous`, the eight-frame pilot in
`models/autonomous_pilot` with no external guidance. The historical benchmark retains its
four profile names. The assisted `completion` profile uses whole-route glide guidance. The `cruise`
profile uses the clearance-trained checkpoint. Both fly the same corrected lift-limited aircraft.

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run python experiments/eval_model.py --agent autonomous --level test:boss --eval-episodes 3 --out experiments/results/demo
```

- Historical profiles live in `experiments/profiles.py`. Each pairs exact weights with its observation and guidance settings.
- Training runs through `experiments/run.py`. The [experiment guide](experiments/README.md) includes the checkpoint-producing recipes.
- Physics, sensors, weather, routes and cockpit-only guidance live in `soaring_rl/envs/`. Audit and scenario panels live in `experiments/overnight/`.
- Use `experiments/benchmark.py` for same-seed comparisons. Freeze a checkpoint before scoring. Count physical completions and report the 300 m reserve, landouts and timeouts alongside paired cruise performance.
- Keep demonstration, checkpoint selection, confirmation and test seeds separate. The 17 historical sweep buckets use 30 starts each; the expanded release panels are defined in `experiments/overnight/panels.py` and `experiments/benchmark.py`.
- Log commands, seeds and unsuccessful experiments in [EXPERIMENTS.md](experiments/EXPERIMENTS.md). Keep periodic checkpoints and raw working outputs under ignored `experiments/results/`. Use one torch thread per worker.
- README flight animations come from scored trajectories. Keep their case IDs and benchmark manifest with the published scorecard. Earlier simulator scores and media in the experiment log describe their recorded revisions.
- Sparse lift, strong winds and centring narrow thermals remain important failure modes. Improving shaped return alone is insufficient evidence of better flying.

## Original pipeline (kept for reference)

Behavioural cloning on 348 WeGlide flights (LSTM, 12D state), then recurrent PPO with a
13D observation via `scripts/train_e2e.py`, `train_il.py`, `train_rl.py`. Its checkpoints are
in `checkpoints/bc/` and `checkpoints/ppo/best_model.zip`. Known issue: the BC pitch label is a
climb-angle proxy while the env's pitch is a speed command, so pitch does not transfer. Docs:
`docs/architecture.md`, `docs/training.md`, `docs/training-guide.md`, `docs/data-pipeline.md`.
