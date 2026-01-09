# Soaring-DL: WeGlide Flight Analysis & RL Training

A complete pipeline for downloading, analyzing, and visualizing soaring flights from WeGlide, plus reinforcement learning for training autonomous soaring policies.

## Features

### Data Pipeline
- **Airport-Based Download**: Fetch flights from Florida airports (Seminole Lake, Zephyrhills)
- **Thermal Detection**: Rule-based algorithm to detect thermalling segments
- **Circle Fitting**: Estimate thermal center and radius using Pratt's algebraic method
- **SQLite Storage**: Store 348 flights with ~1,500 detected thermals

### Reinforcement Learning
- **Imitation Learning**: LSTM-based behavioral cloning from expert pilot data
- **PPO Fine-tuning**: Initialize RL from IL checkpoint for faster convergence
- **Simulation Environment**: Gymnasium-compatible with ASK-21 glider physics
- **Curriculum Learning**: Progressive difficulty (easy → expert)

### Visualization
- **Interactive Viewer**: Three.js-based flight visualization
- **Training Diagnostics**: Plots for IL and PPO training metrics
- **Agent Videos**: Animated bird's eye and side view of trained agents

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for Python environment and dependency management.

```bash
# Clone the repository
git clone <repo-url>
cd soaring-dl

# Install dependencies with uv
uv sync

# Or create a virtual environment manually
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

## Quick Start

### 1. Download and Process Flights

```bash
# Download flights from Florida airports (recommended)
uv run python data.py download --airports seminole zephyrhills

# This fetches all flights from Seminole Lake and Zephyrhills airports
# Much more efficient than global download with Florida filtering
```

**Available airports:**
- `seminole` - Seminole Lake Gliderport (ID: 178587)
- `zephyrhills` - Zephyrhills (ID: 183052)

You can also search for any airport by name or use the WeGlide airport ID directly.

### 2. Export Data for Visualization

```bash
# Export all Florida flights to JSON
uv run python data.py export --all

# Export a specific flight
uv run python data.py export --flight-id 12345

# Export thermal summary (all thermals across flights)
uv run python data.py export --summary
```

### 3. View Flights

```bash
# Start the local viewer server
uv run python viz/server.py

# Open http://localhost:8000 in your browser
# Load a flight JSON from viz_data/
```

### 4. Train Imitation Learning Model

Train an LSTM policy using behavioral cloning on expert pilot data:

```bash
# Basic training (uses GPU if available)
uv run python scripts/train_il.py

# Full training with all options
uv run python scripts/train_il.py \
    --db fl_weglide.sqlite \
    --epochs 100 \
    --batch-size 64 \
    --lr 1e-4 \
    --hidden-size 256 \
    --num-layers 2 \
    --seq-len 64 \
    --checkpoint-dir checkpoints/bc \
    --tensorboard-log tensorboard_logs/bc
```

**IL Training Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--db` | fl_weglide.sqlite | SQLite database path |
| `--epochs` | 100 | Number of training epochs |
| `--batch-size` | 64 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--weight-decay` | 1e-5 | L2 regularization |
| `--hidden-size` | 256 | LSTM hidden size |
| `--num-layers` | 2 | Number of LSTM layers |
| `--dropout` | 0.1 | Dropout probability |
| `--seq-len` | 64 | Sequence length (~5 min at 5s sampling) |
| `--stride` | 16 | Stride between sequences (75% overlap) |
| `--gradient-clip` | 1.0 | Gradient clipping norm |
| `--early-stopping` | 10 | Early stopping patience |
| `--checkpoint-dir` | checkpoints/bc | Checkpoint directory |
| `--tensorboard-log` | tensorboard_logs/bc | TensorBoard log directory |
| `--augment` | False | Enable data augmentation |

**Outputs:**
- `checkpoints/bc/best_model.pt` - Best model checkpoint
- `checkpoints/bc/results.json` - Training results and metrics
- `checkpoints/bc/normalizer.npz` - Feature normalizer
- `checkpoints/bc/splits.json` - Train/val/test split IDs
- `tensorboard_logs/bc/` - TensorBoard event files

### 5. Train PPO with IL Initialization

Fine-tune the IL model with Proximal Policy Optimization (PPO):

```bash
# Train PPO initialized from IL checkpoint (recommended)
uv run python scripts/train_rl.py --timesteps 1000000

# Train from scratch without IL initialization
uv run python scripts/train_rl.py --no-bc --timesteps 1000000

# With curriculum learning (progressive difficulty)
uv run python scripts/train_rl.py --curriculum --curriculum-level easy

# Full training with all options
uv run python scripts/train_rl.py \
    --timesteps 2000000 \
    --n-envs 8 \
    --lr 3e-5 \
    --batch-size 256 \
    --bc-checkpoint checkpoints/bc/best_model.pt \
    --checkpoint-dir checkpoints/ppo \
    --tensorboard-log tensorboard_logs/ppo \
    --eval-freq 10000
```

**PPO Training Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--timesteps` | 1000000 | Total training timesteps |
| `--n-envs` | 4 | Number of parallel environments |
| `--lr` | 3e-5 | Learning rate |
| `--batch-size` | 256 | Minibatch size |
| `--n-steps` | 2048 | Steps per rollout |
| `--n-epochs` | 10 | PPO epochs per update |
| `--gamma` | 0.995 | Discount factor |
| `--clip-range` | 0.1 | PPO clip range |
| `--ent-coef` | 0.005 | Entropy coefficient |
| `--bc-checkpoint` | checkpoints/bc/best_model.pt | IL checkpoint for initialization |
| `--no-bc` | False | Train from scratch (no IL init) |
| `--curriculum` | False | Enable curriculum learning |
| `--curriculum-level` | easy | Starting curriculum level |
| `--task-distance` | 50.0 | Task distance (km) |
| `--thermal-density` | 0.3 | Thermals per km² |
| `--wind-speed` | 5.0 | Wind speed (m/s) |
| `--checkpoint-dir` | checkpoints/ppo | Checkpoint directory |
| `--tensorboard-log` | tensorboard_logs/ppo | TensorBoard log directory |
| `--eval-freq` | 10000 | Evaluation frequency (steps) |
| `--save-freq` | 50000 | Checkpoint save frequency |

**Outputs:**
- `checkpoints/ppo/best_model.zip` - Best model checkpoint
- `checkpoints/ppo/final_model.zip` - Final model
- `checkpoints/ppo/training_info.json` - Training configuration
- `tensorboard_logs/ppo/` - TensorBoard event files

### 6. Monitor Training with TensorBoard

Both IL and PPO training log metrics to TensorBoard:

```bash
# Start TensorBoard (in a separate terminal)
uv run tensorboard --logdir tensorboard_logs/

# Or monitor specific training
uv run tensorboard --logdir tensorboard_logs/bc   # IL only
uv run tensorboard --logdir tensorboard_logs/ppo  # PPO only

# Open http://localhost:6006 in your browser
```

**IL Metrics (tensorboard_logs/bc/):**
| Metric | Description |
|--------|-------------|
| `train/loss` | Training loss per epoch |
| `val/loss` | Validation loss per epoch |
| `train/bank_loss` | Bank angle prediction loss |
| `train/pitch_loss` | Pitch prediction loss |
| `val/bank_loss` | Validation bank loss |
| `val/pitch_loss` | Validation pitch loss |
| `train/learning_rate` | Learning rate schedule |

**PPO Metrics (tensorboard_logs/ppo/):**
| Metric | Description |
|--------|-------------|
| `rollout/ep_rew_mean` | Mean episode reward |
| `rollout/ep_len_mean` | Mean episode length |
| `train/policy_gradient_loss` | Policy loss |
| `train/value_loss` | Value function loss |
| `train/entropy_loss` | Entropy (exploration) |
| `train/approx_kl` | KL divergence (policy stability) |
| `train/clip_fraction` | PPO clip fraction |
| `train/explained_variance` | Value function quality |
| `train/learning_rate` | Current learning rate |
| `eval/mean_reward` | Evaluation reward |

### 7. Generate Diagnostics & Videos

Generate comprehensive training visualizations:

```bash
# Generate all diagnostics (IL + PPO + video)
uv run python scripts/diagnostics.py

# IL diagnostics only
uv run python scripts/diagnostics.py --il-only

# PPO diagnostics only
uv run python scripts/diagnostics.py --ppo-only

# Video only (uses best available model)
uv run python scripts/diagnostics.py --video-only

# Video with specific model
uv run python scripts/diagnostics.py --video-only --model checkpoints/ppo/best_model.zip

# Customize video settings
uv run python scripts/diagnostics.py \
    --video-only \
    --video-steps 1800 \
    --video-fps 10 \
    --task-distance 50 \
    --thermal-density 0.3
```

**Diagnostics Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--il-only` | False | Only generate IL diagnostics |
| `--ppo-only` | False | Only generate PPO diagnostics |
| `--video-only` | False | Only generate video |
| `--bc-dir` | checkpoints/bc | BC checkpoint directory |
| `--ppo-dir` | checkpoints/ppo | PPO checkpoint directory |
| `--tensorboard-dir` | tensorboard_logs/ppo | TensorBoard log directory |
| `--model` | auto | Model for video (auto-detects) |
| `--output-dir` | plots | Output directory for plots |
| `--video-dir` | videos | Output directory for videos |
| `--video-steps` | 1800 | Max steps for video recording |
| `--video-fps` | 10 | Video frames per second |
| `--summary-only` | False | Only generate summary image |
| `--task-distance` | 50.0 | Task distance for video (km) |
| `--thermal-density` | 0.3 | Thermal density for video |

**Outputs:**

*IL Diagnostics (`plots/il_diagnostics.png`):*
- Training/validation loss curves by epoch
- Learning rate schedule
- Test metrics (MSE, correlation, smoothness)
- Data split visualization
- Model architecture diagram
- Action correlation visualization

*PPO Diagnostics (`plots/ppo_diagnostics.png`):*
- Episode reward progression
- Episode length over time
- Policy and value loss curves
- Entropy and KL divergence
- Learning rate and clip fraction
- Explained variance

*Videos (`videos/`):*
- `flight.mp4` - Animated dual-view video (bird's eye + side view)
- `flight_summary.png` - Summary image with flight trajectory

## Project Structure

```
soaring-dl/
├── data.py                    # WeGlide data pipeline
├── fl_weglide.sqlite          # SQLite database (348 Florida flights)
│
├── soaring_rl/                # RL training package
│   ├── data/                  # Data loading & preprocessing
│   │   ├── loader.py          # FlightDataLoader
│   │   ├── preprocessing.py   # Feature engineering (12D state)
│   │   ├── dataset.py         # PyTorch dataset (sliding windows)
│   │   └── splits.py          # Train/val/test splits
│   │
│   ├── models/                # Neural networks
│   │   ├── base.py            # BasePolicy interface
│   │   └── lstm_policy.py     # LSTM policy (256 hidden, 2 layers)
│   │
│   ├── imitation/             # Behavioral cloning
│   │   ├── bc_trainer.py      # BC training loop
│   │   ├── losses.py          # Action prediction loss
│   │   └── metrics.py         # IL evaluation metrics
│   │
│   ├── envs/                  # Gymnasium environment
│   │   ├── soaring_env.py     # Main env + CurriculumSoaringEnv
│   │   ├── glider_dynamics.py # ASK-21 3-DoF physics
│   │   ├── thermal_model.py   # Thermals calibrated to WeGlide
│   │   ├── wind_model.py      # Wind shear & turbulence
│   │   └── task.py            # Triangle task geometry
│   │
│   ├── rl/                    # PPO training
│   │   ├── ppo_trainer.py     # PPO with IL initialization
│   │   ├── curriculum.py      # Curriculum learning
│   │   └── rewards.py         # Reward configuration
│   │
│   └── evaluation/            # Diagnostics & visualization
│       ├── diagnostics.py     # Training plots
│       └── video.py           # Agent video rendering
│
├── scripts/
│   ├── train_il.py            # IL training CLI
│   ├── train_rl.py            # PPO training CLI
│   └── diagnostics.py         # Generate plots & videos
│
├── checkpoints/               # Model checkpoints
│   ├── bc/                    # IL models
│   └── ppo/                   # PPO models
│
├── plots/                     # Training diagnostics
├── videos/                    # Agent videos
│
└── viz/                       # Flight viewer
    ├── index.html
    ├── viewer.js
    └── server.py
```

## CLI Reference

### Download Command

```bash
uv run python data.py download [OPTIONS]

Options:
  --airports NAME [NAME ...]   Filter by airports (e.g., seminole zephyrhills)
  --max-flights INT            Maximum flights to fetch (default: 200)
  --db PATH                    SQLite database path (default: fl_weglide.sqlite)
  --no-fixes                   Don't store all GPS fixes (reduces DB size)
```

**Examples:**
```bash
# Download from specific airports (recommended for Florida)
uv run python data.py download --airports seminole zephyrhills

# Download from a single airport
uv run python data.py download --airports seminole

# Search for an airport by name
uv run python data.py download --airports "Seminole Lake"

# Use WeGlide airport ID directly
uv run python data.py download --airports 178587

# Global download with Florida bounding box filter (less efficient)
uv run python data.py download --max-flights 500
```

### Export Command

```bash
uv run python data.py export [OPTIONS]

Options:
  --db PATH           SQLite database path (default: fl_weglide.sqlite)
  --flight-id INT     Export a specific flight
  --all               Export all Florida flights
  --summary           Export thermal summary JSON
  --output-dir PATH   Output directory (default: viz_data)
```

## Database Schema

### flights
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Primary key |
| date | TEXT | Flight date (ISO format) |
| pilot | TEXT | Pilot name |
| source | TEXT | Data source (e.g., 'weglide') |
| in_florida | INTEGER | 1 if flight is in Florida |
| igc_url | TEXT | URL to IGC file |
| downloaded_at | TEXT | Download timestamp |
| download_status | TEXT | success/error/no_url |
| error_message | TEXT | Error details if any |

### fixes
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Foreign key to flights |
| t | INTEGER | Time in seconds from flight start |
| lat | REAL | Latitude in degrees |
| lon | REAL | Longitude in degrees |
| alt_m | REAL | Altitude in meters |
| climb_rate | REAL | Vertical speed (m/s) |
| turn_rate | REAL | Turn rate (deg/s) |

### thermals
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Foreign key to flights |
| idx | INTEGER | Thermal index within flight |
| start_t | INTEGER | Start time (seconds) |
| end_t | INTEGER | End time (seconds) |
| direction | INTEGER | +1 right, -1 left |
| center_lat | REAL | Thermal center latitude |
| center_lon | REAL | Thermal center longitude |
| radius_m | REAL | Thermal radius in meters |
| avg_climb | REAL | Average climb rate (m/s) |
| net_gain | REAL | Net altitude gain (m) |
| turns | REAL | Number of complete turns |

## Thermal Detection Algorithm

The thermal detector uses a rule-based approach:

1. **Feature Extraction**: Compute heading, turn rate, and climb rate from GPS fixes
2. **Sliding Window Classification**: For each window, check:
   - Duration >= 90 seconds
   - Accumulated turn >= 360 degrees
   - Mean absolute turn rate >= 3 deg/s
   - Direction consistency >= 0.75 (mostly same turn direction)
3. **Segment Merging**: Merge adjacent classified windows
4. **Circle Fitting**: Fit a circle to the ground track using Pratt's method to estimate center and radius

## Visualization

The viewer provides:

- **Interactive Map View**:
  - Flight track with thermal segments highlighted in orange
  - Pan by dragging, zoom with scroll wheel
  - Double-click to reset view
- **Thermal Circles**:
  - Green circles showing detected thermal centers and radii
  - Center point and radius line for each thermal
  - Circles sized to encompass all thermal points
- **Scored Route**:
  - Pink overlay showing the WeGlide-scored route
  - Matches the route displayed on WeGlide website
- **Altitude Profile**: Time vs altitude with climb/sink coloring
- **Time Scrubber**: Animate through the flight
- **Thermal List**: Click to highlight individual thermals

## Reinforcement Learning Pipeline

### Architecture

The RL pipeline uses imitation learning (behavioral cloning) as initialization for PPO:

1. **Data**: 348 Florida flights with ~3,000 GPS fixes each
2. **State Space (12D)**: position, velocity, attitude, rates, navigation
3. **Action Space (2D)**: bank angle (±60°), pitch/speed control
4. **Model**: LSTM with 256 hidden units, 2 layers

### Simulation Environment

The Gymnasium environment (`SoaringEnv`) includes:

- **Glider Physics**: ASK-21 3-DoF point-mass model
  - Mass: 500 kg, Wing area: 17.95 m², Best L/D: 34
  - Coordinated turn dynamics, stall modeling
- **Thermal Model**: Calibrated to WeGlide data
  - Radius: 270-1250m (lognormal distribution)
  - Strength: 0.2-2.4 m/s
  - Lenschow-Stephens vertical profile
- **Wind Model**: Shear and Dryden turbulence
- **Task**: Triangle cross-country with waypoints

### Curriculum Levels

| Level | Task Distance | Thermal Density | Wind |
|-------|---------------|-----------------|------|
| Easy | 30 km | 0.5/km² | 2 m/s |
| Medium | 50 km | 0.3/km² | 5 m/s |
| Hard | 100 km | 0.2/km² | 10 m/s |
| Expert | 150 km | 0.15/km² | 15 m/s |

### Training Results

**IL (Behavioral Cloning):**
| Metric | Value |
|--------|-------|
| Best Validation Loss | 0.0003 |
| Test Action MSE | 0.0001 |
| Test Action Correlation | 0.9994 |
| Test Smoothness | 0.9908 |
| Training Time (GPU) | ~5 min |
| Training Time (CPU) | ~28 min |

**PPO (after IL initialization):**
- Faster convergence due to IL warm-start
- Improved exploration with entropy bonus
- Stable training with low KL divergence

## Configuration

### Florida Airports

The following airports are built-in shortcuts:

| Name | Airport ID | Location |
|------|------------|----------|
| `seminole` | 178587 | Seminole Lake Gliderport |
| `zephyrhills` | 183052 | Zephyrhills |

You can add more airports by searching for them by name or using their WeGlide airport ID.

### Florida Bounding Box

When using global download (without `--airports`), flights are filtered using:
- Latitude: 24.3° to 31.2° N
- Longitude: -87.7° to -79.7° W

## Development

```bash
# Install dev dependencies
uv sync --dev

# Run linter
uv run ruff check .

# Run tests
uv run pytest
```

## License

MIT License - see LICENSE file for details.
