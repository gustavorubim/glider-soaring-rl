# CLAUDE.md

@AGENTS.md

The goal and rules for new pilots are at the top of that guide, and [docs/roadmap.md](docs/roadmap.md) has
the plan. Read both before starting new training or simulator work.

The guide above is the source of truth for this repository: what the current agent is, where
it lives (`models/world/`), how to evaluate and retrain it, the seed conventions and
the open problems.

Quick reminders:

- Run things with `uv run` (`uv run pytest`, `uv run ruff check .`).
- New pilots: train with `experiments/world_train.py`, score with `experiments/world_tools.py` (see `models/world/README.md`).
- Older pilots: train with `experiments/run.py`, not `scripts/train_rl.py` (that is the original pipeline).
- Evaluate packaged pilots with `--agent` in `experiments/eval_model.py` and `experiments/eval_suite.py`
  (default `autonomous`). Pass `--config` with a run's `config.json` only alongside `--model`.
- New pilots may not see the cloud map or any other simulator truth, and must set their reward explicitly.
- Log every run and result in `experiments/EXPERIMENTS.md`.
