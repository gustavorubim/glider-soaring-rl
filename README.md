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
uv run python scripts/train_il.py --db fl_weglide.sqlite --epochs 100 --batch-size 64 --lr 1e-4 --hidden-size 256 --num-layers 2 --seq-len 64 --checkpoint-dir checkpoints/bc --tensorboard-log tensorboard_logs/bc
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
uv run python scripts/train_rl.py --timesteps 5000000

# Train from scratch without IL initialization
uv run python scripts/train_rl.py --no-bc --timesteps 5000000

# With curriculum learning (progressive difficulty)
uv run python scripts/train_rl.py --curriculum --curriculum-level easy

# Full training with BC init, curriculum, and normalization (recommended)
uv run python scripts/train_rl.py --timesteps 10000000 --curriculum --curriculum-level easy --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --n-envs 16

# Full training with all options
uv run python scripts/train_rl.py --timesteps 10000000 --n-envs 16 --lr 3e-5 --batch-size 256 --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --checkpoint-dir checkpoints/ppo --tensorboard-log tensorboard_logs/ppo --eval-freq 10000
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
uv run tensorboard --logdir tensorboard_logs --bind_all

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
│   │   ├── preprocessing.py   # Feature engineering (12D IL state)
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
2. **State Space (13D RL; 12D IL)**: position, velocity, rates, navigation (+ thermal_lift in RL)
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

# Run tests (32 tests covering preprocessing, env, and normalization)
uv run pytest tests/ -v
```

## License

MIT License - see LICENSE file for details.

---

# Technical Details

This section provides in-depth technical documentation for developers and researchers interested in the implementation details, design decisions, and architecture of the soaring RL system.

## System Architecture

The system follows a two-stage learning pipeline: Imitation Learning (IL) from expert pilots, followed by Reinforcement Learning (RL) fine-tuning.

```mermaid
flowchart TB
    subgraph Data["Data Pipeline"]
        WG[WeGlide API] --> FL[Flight Data]
        FL --> TD[Thermal Detection]
        TD --> DB[(SQLite DB)]
    end

    subgraph IL["Imitation Learning"]
        DB --> FE[Feature Engineering]
        FE --> DS[PyTorch Dataset]
        DS --> BC[Behavioral Cloning]
        BC --> ILM[IL Model Checkpoint]
    end

    subgraph RL["Reinforcement Learning"]
        ILM --> PPO[RecurrentPPO]
        ENV[SoaringEnv] --> PPO
        NORM[Normalizer] --> PPO
        CUR[Curriculum] --> PPO
        PPO --> RLM[RL Model Checkpoint]
    end

    subgraph Eval["Evaluation"]
        RLM --> VID[Video Renderer]
        RLM --> DIAG[Diagnostics]
        RLM --> TB[TensorBoard]
    end
```

## State Space Design

### The 10-Dimensional Observation

The state space was carefully designed to:
1. **Match between IL and RL** - Identical features in both pipelines
2. **Prevent action leakage** - Bank/pitch are NOT included in state
3. **Provide sufficient information** - All needed for flight decisions

```mermaid
graph LR
    subgraph Position["Position (3D)"]
        X[x: East position]
        Y[y: North position]
        ALT[alt: Altitude]
    end

    subgraph Velocity["Velocity (3D)"]
        VX[vx: East velocity]
        VY[vy: North velocity]
        VZ[vz: Vertical velocity]
    end

    subgraph Rates["Angular Rates (2D)"]
        RR[roll_rate: Bank change rate]
        YR[yaw_rate: Turn rate]
    end

    subgraph Navigation["Navigation (2D)"]
        HDG[heading: Direction]
        GS[groundspeed: Horizontal speed]
    end
```

**State Array Structure (IL 12D; RL adds thermal_lift as 13th feature):**

| Index | Feature | Units | Description |
|-------|---------|-------|-------------|
| 0 | x | meters | East position (local frame) |
| 1 | y | meters | North position (local frame) |
| 2 | alt | meters | Altitude above ground |
| 3 | vx | m/s | Velocity east component |
| 4 | vy | m/s | Velocity north component |
| 5 | vz | m/s | Vertical velocity (climb rate) |
| 6 | roll_rate | rad/s | Rate of bank angle change |
| 7 | yaw_rate | rad/s | Turn rate |
| 8 | heading | radians | Direction (0=North, π/2=East) |
| 9 | groundspeed | m/s | Horizontal speed |
| 10 | dist_to_wp | m | Distance to waypoint (IL uses lookahead waypoint) |
| 11 | bearing_to_wp | radians | Bearing to waypoint (0=North, ?/2=East) |
| 12 | thermal_lift | m/s | Estimated lift (RL observation only) |

### Preventing Action Leakage

A critical design decision: **bank and pitch angles are NOT included in the state**.

```mermaid
graph TD
    subgraph Problem["The Leakage Problem"]
        BS[Bank in State] --> PRED[Model predicts bank]
        PRED --> ID[Identity function!]
        ID --> NOGEN[No generalization]
    end

    subgraph Solution["Our Solution"]
        KINEMATIC[turn_rate, climb_rate] --> DERIVE[Derive bank/pitch]
        DERIVE --> ACTION[Action labels]
        STATE[12D (IL) / 13D (RL) State] --> MODEL
        MODEL --> PREDICT[Predict actions]
        ACTION --> LOSS[Compute loss]
        PREDICT --> LOSS
    end
```

Bank and pitch are **computed** from kinematics for action labels but **excluded** from the observation:

```python
# Action derivation (for labels, not features)
bank = np.arctan2(groundspeed * turn_rate_rad, G)
action_bank = bank / np.radians(60.0)  # Normalize to [-1, 1]

# State array (IL 12D) - NO bank, NO pitch
state_il = [x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading, groundspeed, dist_to_wp, bearing_to_wp]
# RL observation adds thermal_lift as 13th feature
state_rl = state_il + [thermal_lift]
```

## Action Space

The action space is 2-dimensional continuous:

```mermaid
graph LR
    subgraph Actions["2D Action Space"]
        BANK["bank_cmd ∈ [-1, 1]"]
        PITCH["pitch_cmd ∈ [-1, 1]"]
    end

    BANK --> BANKSCALE["→ ±60° bank angle"]
    PITCH --> PITCHSCALE["→ Speed control (±10 m/s from best glide)"]
```

| Action | Range | Physical Mapping | Effect |
|--------|-------|------------------|--------|
| bank_cmd | [-1, 1] | ±60° bank angle | Controls turn rate |
| pitch_cmd | [-1, 1] | Speed adjustment | -1 = faster, +1 = slower |

## Neural Network Architecture

### LSTM Policy Network

```mermaid
graph TB
    subgraph Input["Input Layer"]
        OBS["Observation [B, T, 12] (IL) / [B, T, 13] (RL)"]
    end

    subgraph Encoder["Encoder Block"]
        FC1["Linear(10 → 128)"]
        LN["LayerNorm(128)"]
        RELU1["ReLU"]
        DROP1["Dropout(0.1)"]
    end

    subgraph RNN["LSTM Stack"]
        LSTM["LSTM(128 → 256, 2 layers)"]
        HIDDEN["Hidden State [h, c]"]
    end

    subgraph Decoder["Decoder Block"]
        FC2["Linear(256 → 128)"]
        RELU2["ReLU"]
        DROP2["Dropout(0.1)"]
        FC3["Linear(128 → 2)"]
        TANH["Tanh (normalize to [-1,1])"]
    end

    OBS --> FC1 --> LN --> RELU1 --> DROP1
    DROP1 --> LSTM
    HIDDEN --> LSTM
    LSTM --> FC2 --> RELU2 --> DROP2 --> FC3 --> TANH
    TANH --> ACT["Action [B, T, 2]"]
```

**Key Design Choices:**

1. **LayerNorm after encoder** - Stabilizes training, especially for BC
2. **2-layer LSTM** - Captures temporal dependencies (~5 min sequences)
3. **Shared LSTM for actor** - RecurrentPPO uses shared features
4. **Tanh output** - Natural [-1, 1] action bounds

### Weight Initialization

```python
# LSTM: Orthogonal (prevents gradient explosion/vanishing)
nn.init.orthogonal_(lstm_weights)

# Linear: Xavier uniform (balanced gradients)
nn.init.xavier_uniform_(linear_weights)

# Biases: Zero initialization
nn.init.zeros_(biases)
```

## Normalization Pipeline

Ensuring IL and RL see identically normalized observations is critical.

```mermaid
sequenceDiagram
    participant IL as IL Training
    participant NORM as StateNormalizer
    participant FILE as normalizer.npz
    participant RL as RL Training
    participant WRAP as NormalizedObservationWrapper

    IL->>NORM: fit(training_states)
    NORM->>NORM: Compute mean, std
    NORM->>FILE: save(path)

    RL->>FILE: load_normalizer(path)
    FILE->>WRAP: Create wrapper
    WRAP->>RL: Wrapped environment

    Note over RL,WRAP: Every observation is<br/>normalized identically to IL
```

**StateNormalizer Implementation:**

```python
class StateNormalizer:
    def fit(self, states):
        self.mean = np.mean(states, axis=0)  # [10]
        self.std = np.std(states, axis=0)    # [10]
        self.std[self.std < 1e-6] = 1.0      # Prevent /0

    def transform(self, states):
        return (states - self.mean) / self.std
```

**NormalizedObservationWrapper:**

```python
class NormalizedObservationWrapper(gym.ObservationWrapper):
    def observation(self, obs):
        # Apply same normalization as IL training
        return self.normalizer.transform(obs)
```

## Imitation Learning Pipeline

### Data Flow

```mermaid
flowchart LR
    subgraph Source["Data Source"]
        DB[(SQLite)]
    end

    subgraph Load["Loading"]
        LOADER[FlightDataLoader]
    end

    subgraph Process["Processing"]
        FE[FeatureEngineering]
        PF[ProcessedFlight]
    end

    subgraph Dataset["PyTorch Dataset"]
        SW[SlidingWindowDataset]
        SEQ["Sequences [64, 10]"]
        ACT["Actions [64, 2]"]
    end

    subgraph Training["Training Loop"]
        MODEL[LSTMPolicy]
        LOSS[MSE Loss]
        OPT[AdamW]
    end

    DB --> LOADER --> FE --> PF --> SW
    SW --> SEQ --> MODEL
    MODEL --> PRED[Predictions]
    PRED --> LOSS
    ACT --> LOSS
    LOSS --> OPT --> MODEL
```

### Sliding Window Dataset

```mermaid
graph TB
    subgraph Flight["Flight Data (N timesteps)"]
        T1[t=0] --- T2[t=1] --- T3[t=2] --- T4[...] --- TN[t=N]
    end

    subgraph Windows["Sliding Windows"]
        W1["Window 1: [0:64]"]
        W2["Window 2: [16:80]"]
        W3["Window 3: [32:96]"]
        WN["Window K: [N-64:N]"]
    end

    Flight --> |"seq_len=64<br/>stride=16"| Windows
```

**Parameters:**
- `seq_len = 64` (~5 minutes at 5s sampling)
- `stride = 16` (75% overlap for data augmentation)
- `batch_size = 64`

### Training Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | AdamW | Better weight decay handling |
| Learning Rate | 1e-4 | Standard for LSTM training |
| Weight Decay | 1e-5 | Mild regularization |
| Gradient Clip | 1.0 | Prevent LSTM explosion |
| Early Stopping | 10 epochs | Prevent overfitting |
| Train/Val/Test | 70/15/15 | Standard split |

## Reinforcement Learning Pipeline

### RecurrentPPO Architecture

```mermaid
graph TB
    subgraph Env["Vectorized Environments"]
        E1[Env 1]
        E2[Env 2]
        E3[Env 3]
        EN[Env N]
    end

    subgraph Policy["RecurrentActorCriticPolicy"]
        FE[EncoderExtractor]
        LSTM[Shared LSTM]
        ACTOR[Actor Head]
        CRITIC[Critic Head]
    end

    subgraph Rollout["Rollout Buffer"]
        OBS[Observations]
        ACT[Actions]
        REW[Rewards]
        DONE[Dones]
        HIDDEN[LSTM States]
    end

    E1 --> OBS
    E2 --> OBS
    E3 --> OBS
    EN --> OBS

    OBS --> FE --> LSTM
    LSTM --> ACTOR --> ACT
    LSTM --> CRITIC --> VALUE[Values]

    ACT --> Env

    OBS --> Rollout
    ACT --> Rollout
    REW --> Rollout
    HIDDEN --> Rollout
```

### BC → PPO Weight Transfer

```mermaid
sequenceDiagram
    participant BC as BC Model
    participant PPO as PPO Policy
    participant ENC as Encoder Weights
    participant LSTM as LSTM Weights

    BC->>BC: Load checkpoint
    BC->>ENC: Extract encoder.0.weight/bias
    BC->>ENC: Extract encoder.1.weight/bias (LayerNorm)
    BC->>LSTM: Extract lstm.weight_ih_l0/l1
    BC->>LSTM: Extract lstm.weight_hh_l0/l1
    BC->>LSTM: Extract lstm.bias_ih_l0/l1
    BC->>LSTM: Extract lstm.bias_hh_l0/l1

    ENC->>PPO: Map to features_extractor.encoder.*
    LSTM->>PPO: Map to lstm_actor.*

    Note over PPO: Actor head randomly initialized<br/>Critic head randomly initialized
```

### PPO Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_steps | 2048 | Rollout length per env |
| batch_size | 256 | Minibatch size |
| n_epochs | 10 | Updates per rollout |
| gamma | 0.995 | High discount (long horizon) |
| clip_range | 0.1 | Conservative updates for fine-tuning |
| ent_coef | 0.005 | Mild exploration |
| learning_rate | 3e-5 | Low for BC initialization |
| max_grad_norm | 0.5 | Gradient clipping |

### LSTM State Management

RecurrentPPO handles LSTM states across episode boundaries:

```mermaid
stateDiagram-v2
    [*] --> Running: reset()
    Running --> Running: step() [not done]
    Running --> EpisodeEnd: step() [done=True]
    EpisodeEnd --> Running: episode_start=True

    note right of Running
        LSTM state carried forward
    end note

    note right of EpisodeEnd
        LSTM state reset
        (h, c) = zeros
    end note
```

```python
# During prediction
action, state = model.predict(
    obs,
    state=lstm_state,           # Previous (h, c)
    episode_start=episode_start, # [True] on new episode
    deterministic=True,
)
```

## Curriculum Learning

### Level Progression

```mermaid
graph LR
    EASY["Easy<br/>30km, 0.5/km², 2m/s"]
    MEDIUM["Medium<br/>50km, 0.3/km², 5m/s"]
    HARD["Hard<br/>100km, 0.2/km², 10m/s"]
    EXPERT["Expert<br/>150km, 0.15/km², 15m/s"]

    EASY -->|"≥50% success<br/>50+ episodes"| MEDIUM
    MEDIUM -->|"≥50% success<br/>100+ episodes"| HARD
    HARD -->|"≥40% success<br/>150+ episodes"| EXPERT
```

### CurriculumCallback Integration

```mermaid
sequenceDiagram
    participant PPO as PPOTrainer
    participant CB as CurriculumCallback
    participant CM as CurriculumManager
    participant ENV as VecEnv

    loop Every Step
        PPO->>CB: on_step(rewards, dones, infos)

        alt Episode Done
            CB->>CM: record_episode(success, reward)
            CM->>CM: Update history

            alt Every 20 Episodes
                CB->>CM: should_advance()?

                alt Success Rate ≥ Threshold
                    CM->>CM: advance_level()
                    CM-->>CB: Log level change
                end
            end
        end
    end
```

## Glider Dynamics Model

### ASK-21 Physical Parameters

```mermaid
graph TB
    subgraph Airframe["ASK-21 Airframe"]
        MASS["Mass: 500 kg"]
        WING["Wing Area: 17.95 m²"]
        SPAN["Wingspan: 17.0 m"]
        AR["Aspect Ratio: 17.0"]
    end

    subgraph Performance["Performance"]
        LD["Best L/D: 34"]
        SINK["Min Sink: 0.65 m/s"]
        VBEST["Best Glide: 24 m/s (85 km/h)"]
    end

    subgraph Limits["Limits"]
        VSTALL["V_stall: 18 m/s"]
        VNE["V_NE: 55 m/s"]
        BANK["Max Bank: ±60°"]
        PITCH["Max Pitch: ±15°"]
    end
```

### Polar Curve

The sink rate is computed from the polar equation:

```
CD = CD0 + K × CL²

Where:
  CD0 = 0.0108 (parasitic drag)
  K = 0.0185 (induced drag factor)

Sink = V / (CL/CD) × load_factor
```

```mermaid
xychart-beta
    title "ASK-21 Speed Polar"
    x-axis "Airspeed (m/s)" [18, 24, 30, 36, 42, 48, 54]
    y-axis "Sink Rate (m/s)" 0.5 --> 3.5
    line [1.2, 0.65, 0.8, 1.1, 1.5, 2.0, 2.7]
```

### Coordinated Turn Model

```mermaid
graph LR
    BANK[Bank Angle φ] --> LOAD["Load Factor<br/>n = 1/cos(φ)"]
    LOAD --> TURN["Turn Rate<br/>ω = g×tan(φ)/V"]
    LOAD --> SINK["Increased Sink<br/>sink × n"]
```

| Bank Angle | Load Factor | Turn Rate (at 25 m/s) | Sink Multiplier |
|------------|-------------|----------------------|-----------------|
| 0° | 1.00 | 0 °/s | 1.0× |
| 30° | 1.15 | 6.5 °/s | 1.15× |
| 45° | 1.41 | 11.3 °/s | 1.41× |
| 60° | 2.00 | 19.5 °/s | 2.0× |

## Thermal Model

### WeGlide Calibration

Based on analysis of ~1,500 detected thermals from 348 Florida flights:

```mermaid
graph TB
    subgraph Statistics["Thermal Statistics"]
        RADIUS["Radius<br/>μ=450m, σ=200m<br/>Range: 270-1250m"]
        STRENGTH["Strength<br/>μ=1.2 m/s, σ=0.5 m/s<br/>Range: 0.2-2.4 m/s"]
    end

    subgraph Distribution["Distribution"]
        LOGNORM["Lognormal Distribution"]
    end

    RADIUS --> LOGNORM
    STRENGTH --> LOGNORM
```

### Thermal Structure

```mermaid
graph TB
    subgraph Vertical["Vertical Profile (Lenschow-Stephens)"]
        TOP["Top (z*=1.0): 0% strength"]
        MID["Peak (z*=0.3-0.4): 100% strength"]
        BASE["Base (z*=0.1): 30% strength"]
        SURFACE["Surface: 0% strength"]
    end

    subgraph Radial["Radial Profile"]
        CORE["Core (r<0.3R): 100% strength"]
        RING["Ring (0.3R<r<R): Gaussian decay"]
        OUTSIDE["Outside (r>R): Compensating sink"]
    end
```

**Vertical Profile Equation:**

```python
def vertical_profile(z_star):
    if z_star < 0.4:
        return 0.6 + 1.0 * z_star  # Increasing with altitude
    else:
        return 1.0 * (1.0 - z_star) / 0.6  # Decreasing toward top
```

**Radial Profile:**

```python
def radial_profile(r, radius):
    if r < radius * 0.3:
        return 1.0  # Strong core
    elif r < radius:
        normalized_r = (r - radius * 0.3) / (radius * 0.7)
        return exp(-2.0 * normalized_r ** 2)  # Gaussian
    else:
        excess = (r - radius) / radius
        return -0.2 * (1.0 - excess)  # Compensating sink
```

## Thermal Detection Algorithm

### Detection Pipeline

```mermaid
flowchart TB
    subgraph Input["Input Data"]
        GPS[GPS Fixes]
        ALT[Altitude]
        TIME[Timestamps]
    end

    subgraph Features["Feature Extraction"]
        HDG[Heading]
        TURN[Turn Rate]
        CLIMB[Climb Rate]
    end

    subgraph Detection["Sliding Window Classification"]
        WIN[90s Window]
        CHECK{Check Criteria}
    end

    subgraph Criteria["Detection Criteria"]
        C1["Turn ≥ 360°"]
        C2["Turn Rate ≥ 3°/s"]
        C3["Direction ≥ 75%"]
        C4["Climb ≥ 0.2 m/s"]
    end

    subgraph Output["Output"]
        MERGE[Merge Adjacent]
        FIT[Circle Fitting]
        THERMAL[Thermal Segments]
    end

    GPS --> HDG --> TURN
    ALT --> CLIMB
    TIME --> WIN

    WIN --> CHECK
    CHECK --> C1 & C2 & C3 & C4
    C1 & C2 & C3 & C4 --> MERGE --> FIT --> THERMAL
```

### Circle Fitting (Pratt's Method)

```mermaid
graph LR
    POINTS["Thermal GPS Points<br/>(lat, lon)"]
    CONVERT["Convert to<br/>Local (x, y)"]
    FIT["Pratt's Algebraic<br/>Circle Fit"]
    RESULT["Center (cx, cy)<br/>Radius r"]

    POINTS --> CONVERT --> FIT --> RESULT
```

**Pratt's Method** minimizes algebraic distance to fit a circle:
1. Center matrix A from (x, y) points
2. Solve eigenvalue problem
3. Extract center and radius from eigenvector

## Reward Shaping

### Reward Components

```mermaid
graph TB
    subgraph Progress["Progress Rewards"]
        WP["Waypoint Progress<br/>+1.0 per km closer"]
        FINISH["Task Complete<br/>+100"]
    end

    subgraph Thermal["Thermal Rewards"]
        CLIMB["Climb Rate<br/>+0.5 × vz (when vz > 0)"]
        CENTER["Thermal Centering<br/>+0.2 when in core"]
    end

    subgraph Safety["Safety Penalties"]
        LOW["Low Altitude<br/>-1.0 when alt < 300m"]
        CRASH["Crash<br/>-100"]
    end

    subgraph Efficiency["Efficiency"]
        STF["Speed-to-Fly<br/>+0.1 when optimal"]
    end

    Progress --> TOTAL[Total Reward]
    Thermal --> TOTAL
    Safety --> TOTAL
    Efficiency --> TOTAL
```

## Testing Strategy

The test suite verifies critical invariants:

```mermaid
graph TB
    subgraph Preprocessing["test_preprocessing.py (9 tests)"]
        P1[State is 12D (IL data)]
        P2[No action leakage]
        P3[Normalizer save/load]
        P4[Transform consistency]
    end

    subgraph Environment["test_env.py (14 tests)"]
        E1[Obs space = 13D Box]
        E2[Action space = 2D [-1,1]]
        E3[reset() returns correct types]
        E4[step() returns 5 values]
        E5[Deterministic with seed]
    end

    subgraph Normalization["test_normalization.py (8 tests)"]
        N1[Wrapper changes obs]
        N2[IL-RL consistency]
        N3[Save/load preserves values]
    end
```

### Key Test Cases

```python
# Verify no action leakage
def test_no_action_leakage(sample_flight):
    state = sample_flight.get_state_array()
    for i in range(10):
        assert not np.allclose(state[:, i], sample_flight.bank)
        assert not np.allclose(state[:, i], sample_flight.pitch)

# Verify IL-RL normalization consistency
def test_wrapper_uses_normalizer_correctly():
    raw_obs = env.reset()
    wrapped_obs = wrapped_env.reset()
    expected = normalizer.transform(raw_obs)
    np.testing.assert_allclose(wrapped_obs, expected)
```

## Performance Considerations

### Vectorized Environments

```mermaid
graph LR
    subgraph Serial["Serial (Slow)"]
        S1[Env] --> S2[Step] --> S3[Wait] --> S4[Next]
    end

    subgraph Parallel["Parallel (Fast)"]
        P1[Env 1] --> STEP[Step All]
        P2[Env 2] --> STEP
        P3[Env 3] --> STEP
        P4[Env N] --> STEP
        STEP --> COLLECT[Collect Results]
    end
```

| n_envs | Throughput | Memory |
|--------|------------|--------|
| 1 | ~500 steps/s | Low |
| 4 | ~1800 steps/s | Medium |
| 8 | ~3200 steps/s | Higher |
| 16 | ~5000 steps/s | High |

### GPU Acceleration

```python
# Automatic device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

# IL Training: ~5 min (GPU) vs ~28 min (CPU)
# PPO Training: ~10× faster on GPU
```

## Future Directions

### Potential Improvements

1. **Multi-Agent Training** - Multiple gliders coordinating
2. **Real Weather Integration** - NOAA forecast data
3. **Transfer Learning** - Train on simulation, deploy on real data
4. **Hierarchical RL** - High-level route planning + low-level control
5. **Transformer Architecture** - Replace LSTM with attention

### Research Questions

- Can RL discover novel thermalling strategies?
- How does curriculum shape final policy behavior?
- What's the minimum IL data needed for effective fine-tuning?

---

## Thermal Prediction from Weather Data

A separate deep learning pipeline that predicts thermal probability heatmaps from ERA5 weather data. This model learns to predict where thermals are likely to occur based on atmospheric conditions, using the detected thermals from WeGlide flights as ground truth.

**See [thermal_prediction_dl.md](thermal_prediction_dl.md) for detailed documentation.**

### Quick Start

#### End-to-End Training (Recommended)

Run the complete pipeline with a single command:

```bash
# Full pipeline: download flights → detect thermals → download weather → train → visualize
uv run python scripts/train_thermal_e2e.py --airports seminole zephyrhills

# With custom options
uv run python scripts/train_thermal_e2e.py \
    --airports seminole zephyrhills \
    --max-flights 500 \
    --max-dates 50 \
    --epochs 100 \
    --batch-size 32

# Skip already-completed steps
uv run python scripts/train_thermal_e2e.py --skip-download --skip-weather
```

**E2E Script Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--airports` | seminole zephyrhills | Airports to download from |
| `--max-flights` | 200 | Max flights per airport |
| `--max-dates` | 30 | Max dates for weather download |
| `--epochs` | 50 | Training epochs |
| `--batch-size` | 16 | Batch size |
| `--skip-download` | False | Skip flight download |
| `--skip-weather` | False | Skip weather download |
| `--skip-training` | False | Skip model training |

**Outputs:**
- `checkpoints/thermal_pred/` - Model checkpoints and training results
- `plots/thermal_pred/` - Diagnostic visualizations
  - `train_comparison_*.png` - Train set heatmap comparisons
  - `test_comparison_*.png` - Test set heatmap comparisons
  - `metrics.png` - Performance metrics bar chart
  - `confusion_matrix.png` - Classification confusion matrix
  - `training_curves.png` - Loss curves over training

#### Step-by-Step (Manual Pipeline)

```bash
# 1. Setup CDS API (one-time)
# Create ~/.cdsapirc with:
#   url: https://cds.climate.copernicus.eu/api
#   key: your-api-key

# 2. Download weather data for flight dates
uv run python scripts/download_weather.py

# 3. Train the thermal prediction model
uv run python scripts/train_thermal_pred.py --epochs 100

# 4. Generate predictions
uv run python scripts/predict_thermals.py --date 2024-03-15

# 5. View predictions in the flight viewer
uv run python viz/server.py
# Open http://localhost:8000 and enable "Show thermal prediction"
```

### Architecture

```
thermal_prediction/
├── data/              # ERA5 download, grid alignment, dataset
├── models/            # U-Net for spatial prediction
├── training/          # Training loop with early stopping
├── inference/         # Prediction from weather data
└── viz/               # Heatmap export for Three.js
```

### Key Features

- **Input**: 21 ERA5 weather variables (CAPE, boundary layer height, temperature, wind, etc.)
- **Output**: Probability heatmap (18x12 grid covering Central Florida)
- **Ground Truth**: ~5,976 thermals detected from ~350 Florida flights
- **Model**: U-Net with Focal + Dice loss for class imbalance
- **Use Case**: Pre-flight planning - predict thermal locations from weather forecasts
