# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Soaring-DL is a pipeline for downloading, analyzing, and visualizing soaring (glider) flights from the WeGlide API, with reinforcement learning capabilities for training autonomous soaring policies. It focuses on Florida airports and includes automatic thermal detection with circle fitting.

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

## Common Commands

```bash
# Install dependencies
uv sync

# Install dev dependencies (includes pytest, ruff)
uv sync --dev

# Download flights from Florida airports
uv run python data.py download --airports seminole zephyrhills

# Export all Florida flights to JSON for visualization
uv run python data.py export --all

# Start the visualization server (serves at http://localhost:8000)
uv run python viz/server.py

# End-to-end training: IL -> RL (recommended)
uv run python scripts/train_e2e.py

# End-to-end with custom options
uv run python scripts/train_e2e.py --skip-il --rl-timesteps 5000000

# Train imitation learning model (behavioral cloning) separately
uv run python scripts/train_il.py --epochs 100 --batch-size 64

# Train PPO with IL initialization (on GPU)
uv run python scripts/train_rl.py --timesteps 1000000 --n-envs 8

# Train PPO from scratch (no IL)
uv run python scripts/train_rl.py --no-bc --timesteps 1000000

# Train with curriculum learning
uv run python scripts/train_rl.py --curriculum --curriculum-level easy

# Generate training diagnostics and plots
uv run python scripts/diagnostics.py

# Generate IL diagnostics only
uv run python scripts/diagnostics.py --il-only

# Generate video of trained agent
uv run python scripts/diagnostics.py --video-only --video-steps 1000

# Run linter
uv run ruff check .

# Run tests
uv run pytest
```

## Architecture

### Core Data Pipeline (`data.py`)

Single-file implementation containing the flight data pipeline:

1. **WeGlide API Integration**: Fetches flights via `/v1/ranking` (airport-based) or `/v1/flight` (global), downloads track data from `/v1/flightdata/{id}`

2. **Thermal Detection Algorithm**:
   - Computes heading and turn rate from GPS fixes
   - Uses sliding window classification (45s window): accumulated turn >= 360°, mean turn rate >= 3°/s, direction consistency >= 0.75
   - Merges adjacent windows into segments (min 90s duration)
   - Fits circles using Pratt's algebraic method to estimate thermal center and radius

3. **SQLite Storage** (`fl_weglide.sqlite`):
   - `flights`: Flight metadata and download status
   - `fixes`: GPS track points with computed climb_rate and turn_rate
   - `thermals`: Detected thermal segments with center/radius/statistics
   - `thermal_points`: Points within each thermal segment

### RL Pipeline (`soaring_rl/`)

Package for training autonomous soaring policies using imitation learning and PPO:

```
soaring_rl/
├── data/                  # Data loading and preprocessing
│   ├── loader.py          # FlightDataLoader: Load from SQLite
│   ├── preprocessing.py   # FeatureEngineering: 12D state features (IL uses 12D)
│   ├── dataset.py         # SoaringSequenceDataset: Sliding windows
│   └── splits.py          # Train/val/test split utilities
│
├── models/                # Neural network architectures
│   ├── base.py            # BasePolicy interface
│   └── lstm_policy.py     # LSTMPolicy and LSTMPolicyWithValue
│
├── imitation/             # Behavioral cloning
│   ├── bc_trainer.py      # BCTrainer: Training loop
│   ├── losses.py          # BCLoss: Multi-component loss
│   └── metrics.py         # ILMetrics: Evaluation metrics
│
├── envs/                  # Gymnasium environment (Numba JIT-optimized)
│   ├── soaring_env.py     # Main env and CurriculumSoaringEnv
│   ├── glider_dynamics.py # ASK-21 3-DoF physics (JIT compiled)
│   ├── thermal_model.py   # ThermalField calibrated to WeGlide (JIT compiled)
│   ├── wind_model.py      # Wind shear and Dryden turbulence (JIT compiled)
│   └── task.py            # TriangleTask geometry
│
└── rl/                    # PPO training
    ├── ppo_trainer.py     # PPOTrainer with IL initialization + encoder padding
    ├── curriculum.py      # CurriculumManager for progressive difficulty
    └── rewards.py         # SoaringReward configuration

scripts/
├── train_e2e.py           # End-to-end IL → RL pipeline (recommended)
├── train_il.py            # Standalone BC training
├── train_rl.py            # Standalone PPO training
├── resume_train_rl.py     # Resume interrupted training
└── diagnostics.py         # Evaluation and video generation
```

### State Features

**IL (12D)** - Processed from raw GPS data:
- Position: `x, y` (local meters)
- Altitude: `alt` (meters)
- Velocity: `vx, vy, vz` (m/s)
- Attitude: `bank, pitch` (radians)
- Rates: `roll_rate, pitch_rate` (rad/s)
- Navigation: `heading, groundspeed`

**RL (13D)** - Same as IL plus:
- Thermal sensing: `thermal_lift` (m/s)

### Action Space (2D)

- `bank_angle`: Normalized [-1, 1] → [-60°, +60°]
- `pitch`: Normalized [-1, 1] → [-15°, +15°]

Actions derived from trajectory kinematics: `bank = atan(v * turn_rate / g)`

### BC→RL Semantics Mismatch (Known Issue)

**Pitch command semantics differ between IL and RL:**
- **IL (preprocessing.py)**: `action_pitch = arctan(vz/groundspeed)` - a climb-angle proxy
- **RL (glider_dynamics.py)**: `pitch_cmd` controls target airspeed via `target_speed = v_best_ld + pitch_cmd * 10.0`

**Navigation target differs:**
- **IL**: `dist_to_wp` uses end-of-flight position as goal
- **RL**: `dist_to_wp` uses current waypoint in triangle task

**Impact**: BC initialization for `pitch` won't transfer well. Bank angle transfers correctly.
PPO will learn the correct speed-to-fly behavior during training.

### Visualization (`viz/`)

- `server.py`: Simple HTTP server with `/api/flights` endpoint
- `viewer.js`: Three.js-based interactive viewer
- Flight JSONs exported to `viz_data/`

## Key Data Structures

- `FlightData`: Flight with GPS fixes and detected thermals
- `ProcessedFlight`: Flight with computed ML features and action labels
- `Thermal`: `center_lat, center_lon, radius_m, avg_climb, net_gain, turns`
- `LSTMPolicy`: 12D state (IL) / 13D (RL) → 256 hidden → 2D action (bank, pitch)

## WeGlide API Notes

- API URL: `https://api.weglide.org`
- Requires browser-like headers to avoid bot protection
- Contest/scored route data comes from `/v1/flightdetail/{id}`
- Track coordinates in flightdata are `[lon, lat]` format

## Training Pipeline

1. **Data**: 348 Florida flights with ~3,000 fixes each, ~1,500 detected thermals
2. **Splits**: 70% train / 15% val / 15% test by flight
3. **Sequence**: 64-step sliding windows with stride 16
4. **Model**: LSTM (256 hidden, 2 layers)
5. **Loss**: MSE on bank/pitch + smoothness regularization

## Environment

### SoaringEnv (Gymnasium)

```python
from soaring_rl.envs import SoaringEnv, CurriculumSoaringEnv

# Basic usage
env = SoaringEnv(task_distance_km=50, thermal_density=0.3, wind_speed=5.0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)

# Curriculum learning
env = CurriculumSoaringEnv(level='easy')  # easy, medium, hard, expert
```

### Observation Space (13D)
- `[x, y, alt]`: Position (meters)
- `[vx, vy, vz]`: Velocity (m/s)
- `[bank, pitch]`: Attitude (radians)
- `[roll_rate, pitch_rate]`: Angular rates (rad/s)
- `[dist_to_wp, bearing_to_wp]`: Navigation
- `[thermal_lift]`: Current thermal lift (m/s)

### Action Space (2D, continuous [-1, 1])
- `bank_cmd`: Bank angle command → scaled to ±60°
- `pitch_cmd`: Speed control (negative=faster)

### Reward Components
- **Distance progress** (1.5): Getting closer to waypoints
- **Remaining distance** (0.4): Bonus for task completion progress
- **Thermal exploitation** (0.4): Climb rate when in lift (increased to encourage thermaling)
- **Efficiency** (0.1): Speed-to-fly optimization
- **Safety** (varies): Altitude margin bonus/penalty
- **Anti-loitering** (-0.5): Penalty for circling without gaining altitude

### Glider Physics (ASK-21)
- Mass: 500 kg, Wing area: 17.95 m², Best L/D: 34
- Stall speed: 18 m/s, Never exceed: 55 m/s
- 3-DoF point-mass model with coordinated turns

### Thermal Model
- Calibrated to WeGlide data: radius 270-1250m, strength 0.2-2.4 m/s
- Lenschow-Stephens vertical profile
- Gaussian radial decay with enhanced core

## PPO Training

### PPOTrainer

```python
from soaring_rl.rl import PPOTrainer
from soaring_rl.envs import SoaringEnv

trainer = PPOTrainer(
    env=SoaringEnv(),
    bc_checkpoint='checkpoints/bc/best_model.pt',  # IL initialization
    n_envs=8,
    learning_rate=3e-5,  # Lower LR for fine-tuning
    device='cuda',
)
trainer.train(total_timesteps=1_000_000)
trainer.evaluate(n_episodes=100)
```

### Curriculum Learning

```python
from soaring_rl.rl import CurriculumManager

curriculum = CurriculumManager()
# Levels: easy → medium → hard → expert
# Auto-advances when success_rate > threshold
```

### Key Hyperparameters
- `learning_rate`: 3e-5 (lower for IL fine-tuning)
- `n_steps`: 8192 per env per update
- `batch_size`: 256
- `n_envs`: 16 (default for GPU training)
- `gamma`: 0.995 (high for long-horizon soaring)
- `clip_range`: 0.1 (conservative for fine-tuning)
- `ent_coef`: 0.005 (entropy bonus for exploration)

### Curriculum Levels

| Level | Distance | Thermals/km² | Wind | Success Threshold |
|-------|----------|--------------|------|-------------------|
| Easy | 15 km | 0.5 | 0.5 m/s | 40% |
| Medium | 30 km | 0.5 | 2.0 m/s | 45% |
| Hard | 60 km | 0.35 | 5.0 m/s | 40% |
| Expert | 100 km | 0.25 | 9.0 m/s | 30% |

### BC→RL Weight Transfer

The PPOTrainer automatically handles the 12D→13D observation space mismatch:
- BC model has 12D input (no thermal_lift)
- RL model has 13D input (includes thermal_lift)
- Encoder weights are zero-padded for the extra dimension
- This allows the BC-learned bank behavior to transfer while PPO learns thermal sensing

## Performance Optimizations

The environment uses Numba JIT compilation for ~14x speedup:
- `glider_dynamics.py`: Physics step computation
- `thermal_model.py`: Multi-thermal lift field calculation
- `wind_model.py`: Dryden turbulence generation

Key optimizations:
- Thermal arrays pre-built and passed to JIT functions
- Wind turbulence noise generated in Python with seeded RNG, passed to JIT
- Statistics cached with invalidation on thermal field changes

Expected training FPS: ~4,700 steps/sec with 16 envs on modern GPU.

## Testing

```bash
# Run all tests
uv run pytest

# Run specific test modules
uv run pytest tests/test_env.py -v
uv run pytest tests/test_normalization.py -v

# Run with coverage
uv run pytest --cov=soaring_rl
```

## Output Artifacts

```
checkpoints/
├── bc/
│   ├── best_model.pt          # Best BC policy
│   ├── final_model.pt         # Final BC policy
│   ├── normalizer.npz         # Observation normalization stats
│   └── splits.json            # Train/val/test flight IDs
│
└── ppo/
    ├── best_model.zip         # Best PPO model
    ├── final_model.zip        # Final PPO model
    ├── e2e_results.json       # Combined training metrics
    └── ppo_soaring_*_steps.zip  # Periodic checkpoints (git-ignored)

models/                        # Committed final agents (model.zip + config.json)
tensorboard_logs/              # Training curves (git-ignored)
```
