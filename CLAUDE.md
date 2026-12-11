# CLAUDE.md

@AGENTS.md

The guide above is the source of truth for this repository: what the current agent is, where
it lives (`models/cloud_map_agent/`), how to evaluate and retrain it, the seed conventions and
the open problems.

Quick reminders:

- Run things with `uv run` (`uv run pytest`, `uv run ruff check .`).
- Train with `experiments/run.py`, not `scripts/train_rl.py` (that is the original pipeline).
- Pass a model's `config.json` to `experiments/eval_model.py` and `experiments/eval_suite.py`.
- Log every run and result in `experiments/EXPERIMENTS.md`.
