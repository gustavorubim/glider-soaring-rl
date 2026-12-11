# AGENTS.md

This file provides guidance to AI coding assistants when working with this repository.

## Project Overview

Soaring-DL is a reinforcement learning pipeline for training autonomous glider (sailplane) policies. It downloads real flight data from WeGlide, trains behavioral cloning (BC) policies to imitate expert pilots, then fine-tunes with PPO for cross-country soaring tasks.

**Key Goal**: Train a glider agent to complete triangle cross-country tasks by exploiting thermals for altitude gain.

## Current pipeline (December 2026)

The best agents are trained with `experiments/run.py` (MLP PPO, egocentric 4-frame observations,
energy reward), not with `scripts/train_rl.py`:

- `models/cloud_map_agent/`: final agent for the realistic sky (vario, wind estimate, 7 x 7 cloud map,
  thermals drifting with the wind). `models/general_agent/`: earlier agent with exact sensors.
  Always pass the model's `config.json` to `experiments/eval_model.py` or `experiments/eval_suite.py`.
- Task distributions and test buckets: `soaring_rl/envs/task_generator.py` (`BOSS`, `CURRICULUM`,
  `DENSITY_SWEEP`, `CONDITION_SWEEP`, `TEST_BUCKETS`). Levels in `run.py`: `curr`, `currwind`, `gen`, `test:<bucket>`.
- Sensors and cues: `SoaringEnv(lift_sensor, wind_sensor, thermal_drift, thermal_radius)`, `soaring_rl/envs/clouds.py`,
  `EgocentricObservationWrapper(wind=True, cloud_map=True)`.
- Equations and principles: `docs/theory.md`. Every run and result: `experiments/EXPERIMENTS.md`.
- `experiments/results/`, `tensorboard_logs/`, `videos/`, `plots/` and periodic checkpoints are git-ignored.

## Quick Start

```bash
# Install dependencies
uv sync --dev

# Run tests
uv run pytest

# End-to-end training (recommended)
uv run python scripts/train_e2e.py

# Generate evaluation video
uv run python scripts/diagnostics.py --video-only --video-steps 1000
```

## Architecture Overview

```
soaring_rl/
├── data/           # Data loading from SQLite, feature engineering
├── models/         # LSTM policy networks
├── imitation/      # Behavioral cloning trainer
├── envs/           # Gymnasium environment with physics simulation
└── rl/             # PPO trainer with curriculum learning

scripts/
├── train_e2e.py    # End-to-end IL → RL pipeline
├── train_il.py     # Standalone BC training
├── train_rl.py     # Standalone PPO training
└── diagnostics.py  # Evaluation and visualization
```

## Key Technical Details

### Observation Space

- **IL (Behavioral Cloning)**: 12D state vector from GPS data
- **RL (PPO)**: 13D state vector (12D + thermal_lift sensor)

The PPOTrainer handles this mismatch by zero-padding the encoder weights.

### Action Space

2D continuous actions: `[bank_cmd, pitch_cmd]` in range [-1, 1]
- `bank_cmd`: Bank angle, scaled to ±60°
- `pitch_cmd`: Speed control (negative = faster)

### State Features

```
[x, y, alt, vx, vy, vz, bank, pitch, roll_rate, pitch_rate, dist_to_wp, bearing_to_wp, thermal_lift]
```

### Environment

- **Physics**: ASK-21 glider, 3-DoF point-mass model, coordinated turns
- **Thermals**: Calibrated to WeGlide data (radius 270-1250m, strength 0.2-2.4 m/s)
- **Wind**: Logarithmic profile with Dryden turbulence
- **Performance**: Numba JIT-compiled (~4,700 FPS with 16 envs)

### Training Pipeline

1. **Data Collection**: 348 flights from WeGlide Florida airports
2. **Behavioral Cloning**: LSTM learns expert bank/pitch from trajectories
3. **PPO Fine-tuning**: Curriculum learning (easy → expert difficulty)

### Curriculum Levels

| Level  | Distance | Thermals/km² | Wind    |
|--------|----------|--------------|---------|
| Easy   | 15 km    | 0.5          | 0.5 m/s |
| Medium | 30 km    | 0.5          | 2.0 m/s |
| Hard   | 60 km    | 0.35         | 5.0 m/s |
| Expert | 100 km   | 0.25         | 9.0 m/s |

## Important Files

| File | Purpose |
|------|---------|
| `soaring_rl/envs/soaring_env.py` | Main Gymnasium environment |
| `soaring_rl/envs/glider_dynamics.py` | Physics simulation (JIT) |
| `soaring_rl/envs/thermal_model.py` | Thermal field model (JIT) |
| `soaring_rl/rl/ppo_trainer.py` | PPO with BC initialization |
| `soaring_rl/rl/curriculum.py` | Difficulty progression |
| `scripts/train_e2e.py` | Full training pipeline |

## Common Tasks

### Add a new reward component
Edit `soaring_rl/envs/soaring_env.py` in `_compute_reward()` method.

### Modify curriculum progression
Edit `soaring_rl/rl/curriculum.py` in `CURRICULUM_LEVELS` dict.

### Change glider parameters
Edit `soaring_rl/envs/glider_dynamics.py` constants (mass, wing area, etc).

### Modify thermal generation
Edit `soaring_rl/envs/thermal_model.py` class constants.

## Testing

```bash
uv run pytest                           # All tests
uv run pytest tests/test_env.py -v      # Environment tests
uv run pytest tests/test_normalization.py -v  # Weight transfer tests
```

## Output Artifacts

```
checkpoints/
├── bc/
│   ├── best_model.pt      # BC policy weights
│   └── normalizer.npz     # Observation statistics
└── ppo/
    ├── best_model.zip     # PPO policy
    └── e2e_results.json   # Training metrics

models/                    # Committed final agents (model.zip + config.json)
tensorboard_logs/          # Training curves (git-ignored)
```

## Known Issues

1. **BC→RL pitch semantics differ**: BC learns climb-angle proxy, RL uses speed control. PPO relearns this.
2. **Thermal lifecycle**: thermals drift with the wind when `thermal_drift=True` (on in the realistic buckets) but do not grow and decay. Time-varying mode exists but is not fully tested.
3. **Wind**: the final agent finishes few tasks above about 2 m/s of wind at 10 m; see `experiments/EXPERIMENTS.md`.

## Dependencies

- Python 3.10+
- PyTorch (CPU or CUDA)
- sb3-contrib (RecurrentPPO)
- Gymnasium
- Numba (JIT compilation)
- NumPy

See `pyproject.toml` for full list.
