# CLAUDE.md

@AGENTS.md

The guide above is the source of truth for this repository: what the current agent is, where
it lives (`models/autonomous_pilot/`), how to evaluate and retrain it, the seed conventions and
the open problems.

Quick reminders:

- Run things with `uv run` (`uv run pytest`, `uv run ruff check .`).
- Train with `experiments/run.py`, not `scripts/train_rl.py` (that is the original pipeline).
- Evaluate packaged pilots with `--agent` in `experiments/eval_model.py` and `experiments/eval_suite.py`
  (default `autonomous`). Pass `--config` with a run's `config.json` only alongside `--model`.
- Log every run and result in `experiments/EXPERIMENTS.md`.
