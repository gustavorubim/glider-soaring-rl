# Phase 2 Plan: Reinforcement Learning Pipeline for Cross-Country Soaring

## Overview

Build an RL pipeline for autonomous cross-country soaring using:
1. **Imitation Learning (IL)** as cold start - train LSTM on 348 WeGlide Florida flights
2. **PPO fine-tuning** in a custom simulation environment
3. **Environment** built from scratch, calibrated to real WeGlide thermal data

**Key Decisions:**
- Architecture: LSTM (simpler, proven for trajectories)
- Environment: Build from scratch (clean, full control)
- Glider: Full-size ASK-21 sailplane (matches WeGlide pilot data)
- Goal: Simulation/research only

---

## Directory Structure

```
soaring-dl/
├── data.py                    # [EXISTING] WeGlide data pipeline
├── fl_weglide.sqlite          # [EXISTING] 348 Florida flights
│
├── soaring_rl/                # [NEW] Main RL package
│   ├── data/                  # Phase 1: Data Pipeline
│   │   ├── loader.py          # Load from SQLite, create datasets
│   │   ├── preprocessing.py   # Feature engineering, normalization
│   │   ├── dataset.py         # PyTorch Dataset (sliding windows)
│   │   └── splits.py          # Train/val/test splits (70/15/15)
│   │
│   ├── models/                # Phase 2: IL Models
│   │   ├── lstm_policy.py     # LSTM policy network
│   │   └── base.py            # Base policy interface
│   │
│   ├── imitation/             # Phase 2: Behavioral Cloning
│   │   ├── bc_trainer.py      # BC training loop
│   │   ├── losses.py          # Action prediction losses
│   │   └── metrics.py         # IL evaluation metrics
│   │
│   ├── envs/                  # Phase 3: Environment
│   │   ├── soaring_env.py     # Main Gymnasium environment
│   │   ├── glider_dynamics.py # ASK-21 3-DoF physics
│   │   ├── thermal_model.py   # Calibrated to WeGlide data
│   │   ├── wind_model.py      # Wind shear and turbulence
│   │   └── task.py            # Triangle task geometry
│   │
│   ├── rl/                    # Phase 4: RL Training
│   │   ├── ppo_trainer.py     # PPO with IL initialization
│   │   ├── rewards.py         # Shaped reward function
│   │   └── curriculum.py      # Curriculum learning
│   │
│   └── evaluation/            # Phase 5: Evaluation
│       ├── evaluator.py       # Policy evaluation
│       └── metrics.py         # Performance metrics
│
├── scripts/
│   ├── train_il.py            # IL training script
│   ├── train_rl.py            # RL fine-tuning script
│   └── evaluate.py            # Evaluation script
│
├── configs/                   # Hydra configs
│   ├── bc.yaml
│   └── ppo.yaml
│
└── checkpoints/               # Model checkpoints
```

---

## Phase 1: Data Pipeline

### Available Data
- **348 flights** with ~3,000 GPS fixes each
- **~1,500 thermals** with center, radius (270-1250m), avg_climb (0.2-2.4 m/s)
- Each fix: `t, lat, lon, alt_m, climb_rate, turn_rate`

### State Features (12D)
| Feature | Source | Description |
|---------|--------|-------------|
| x, y | Derived | Local position (meters) |
| alt | fixes.alt_m | Altitude (meters) |
| vx, vy, vz | Derived | Velocity components (m/s) |
| bank, pitch | Derived | Attitude (radians) |
| roll_rate, pitch_rate | Derived | Angular rates |
| dist_to_wp, bearing_to_wp | Task | Navigation info |

### Action Labels (2D)
- **bank_angle**: Derived from `turn_rate` via `bank = atan(v * omega / g)`
- **pitch_proxy**: Derived from `climb_rate` and `groundspeed`

### Dataset Creation
```python
class SoaringSequenceDataset:
    seq_len = 64      # ~5 minutes at 5s sampling
    stride = 16       # 75% overlap
    # Split: 244 train / 52 val / 52 test flights
```

### Key Files to Modify/Create
- `soaring_rl/data/loader.py` - Load from `fl_weglide.sqlite`
- `soaring_rl/data/preprocessing.py` - Reuse `latlon_to_local_m()` from `data.py:60-65`
- `soaring_rl/data/dataset.py` - PyTorch Dataset with sliding windows

---

## Phase 2: Imitation Learning

### LSTM Policy Architecture
```
Input: [batch, seq_len, 12]  # state features
  │
  ▼
FC Encoder: 12 → 128 (LayerNorm, ReLU, Dropout)
  │
  ▼
LSTM: 128 → 256 (2 layers, dropout=0.1)
  │
  ▼
FC Decoder: 256 → 128 → 2 (Tanh)  # bank, pitch normalized [-1, 1]
  │
  ▼
Output: [batch, seq_len, 2]  # action predictions
```

### Behavioral Cloning Training
```yaml
# configs/bc.yaml
model:
  hidden_size: 256
  num_layers: 2
  dropout: 0.1

training:
  epochs: 100
  batch_size: 64
  learning_rate: 1e-4
  weight_decay: 1e-5

loss:
  bank_weight: 1.0
  pitch_weight: 0.5
  smoothness_weight: 0.01  # Penalize jerk
```

### Success Criteria
- Action MSE < 0.2 on held-out flights
- Trajectory similarity (Frechet distance) within 2x of random baseline

---

## Phase 3: Environment (Build from Scratch)

### State Space (12D observation)
```python
observation_space = gym.spaces.Box(shape=(12,), dtype=float32)
# [x, y, alt, vx, vy, vz, bank, pitch, roll_rate, pitch_rate, dist_wp, bearing_wp]
```

### Action Space (2D continuous)
```python
action_space = gym.spaces.Box(low=[-1, -1], high=[1, 1])
# [bank_command, pitch_command] → scaled to [-60°, +60°] and [-15°, +15°]
```

### ASK-21 Glider Dynamics
```python
class GliderDynamics:
    mass = 500.0        # kg (with pilot)
    wing_area = 17.95   # m²
    aspect_ratio = 17.0
    best_ld = 34        # at 85 km/h
    cd0 = 0.01
    # 3-DoF point-mass model with coordinated turns
```

### Thermal Model (Calibrated to WeGlide)
```python
class ThermalField:
    # From 1,500+ detected thermals:
    radius_dist = lognorm(s=0.4, loc=270, scale=400)  # 270-1250m
    strength_dist = lognorm(s=0.5, loc=0.2, scale=0.8)  # 0.2-2.4 m/s

    # Lenschow-Stephens vertical profile
    # Gaussian radial decay with core enhancement
```

### Task Geometry
```python
class TriangleTask:
    # Realistic Florida scales (vs 350-unit in reference)
    total_distance_km = 100-200
    start_radius = 3000m
    turn_radius = 500m
    min_altitude = 150m
```

### Environment Step
```
Action → Dynamics(state, action, wind, thermal_lift) → New State
                                                          │
                    ┌─────────────────────────────────────┘
                    ▼
            Reward + Termination Check
```

---

## Phase 4: RL Fine-tuning (PPO)

### IL → PPO Initialization
1. Load BC checkpoint weights
2. Map encoder + LSTM + action_head to PPO actor
3. Initialize critic randomly
4. Use lower learning rate (3e-5) for fine-tuning

### Reward Shaping
```python
reward = (
    0.6 * distance_progress +      # Progress toward waypoint
    0.2 * thermal_exploitation +   # Climb rate when in lift
    0.1 * efficiency +             # MacCready speed optimality
    0.1 * safety                   # Altitude margin bonus/penalty
)
```

### PPO Hyperparameters
```yaml
# configs/ppo.yaml
algorithm:
  learning_rate: 3e-5
  n_steps: 2048
  batch_size: 256
  n_epochs: 10
  gamma: 0.995
  clip_range: 0.1
  ent_coef: 0.005

policy:
  lstm_hidden_size: 256
  n_lstm_layers: 2

training:
  n_envs: 8
  total_timesteps: 10_000_000
```

### Curriculum Learning
| Stage | Thermal Density | Task Distance | Wind |
|-------|-----------------|---------------|------|
| Easy | 0.5/km² | 50 km | 0-2 m/s |
| Medium | 0.3/km² | 100 km | 0-5 m/s |
| Hard | 0.2/km² | 150 km | 0-10 m/s |
| Full | 0.15/km² | 200 km | 0-15 m/s |

Advance when success rate > 70% over 100 episodes.

---

## Phase 5: Evaluation

### Metrics
| Category | Metric | Target |
|----------|--------|--------|
| Task | Completion rate | > 50% |
| Task | Avg speed | > 60 km/h |
| Thermal | Centering RMSE | < 100m |
| Thermal | Utilization | > 70% |
| Safety | Crash rate | < 10% |

### Ablation Studies
1. **IL-only vs IL+RL**: Expect 20%+ improvement with RL
2. **State space**: 3D (reference) vs 12D (ours)
3. **Reward components**: Contribution of each term
4. **Curriculum**: With vs without progressive difficulty

### Evaluation Commands
```bash
# Evaluate on held-out test flights
uv run python scripts/evaluate.py --checkpoint checkpoints/ppo/best.pt --n-episodes 100

# Compare IL vs IL+RL
uv run python scripts/evaluate.py --compare bc,ppo --n-episodes 100
```

---

## Dependencies (Add to pyproject.toml)

```toml
dependencies = [
    # Existing
    "numpy>=1.24",
    "requests>=2.28",

    # Deep Learning
    "torch>=2.0",

    # RL
    "gymnasium>=0.29",
    "stable-baselines3>=2.2",
    "sb3-contrib>=2.2",  # RecurrentPPO

    # Data
    "pandas>=2.0",
    "scipy>=1.11",

    # Config & Logging
    "hydra-core>=1.3",
    "wandb>=0.16",
    "tensorboard>=2.15",
]
```

---

## Verification Plan

### Phase 1 Verification
```bash
# Test data loading
uv run pytest tests/test_data_loader.py -v

# Verify dataset creation
uv run python -c "from soaring_rl.data import SoaringSequenceDataset; ds = SoaringSequenceDataset(); print(len(ds))"
```

### Phase 2 Verification
```bash
# Train IL model
uv run python scripts/train_il.py --config configs/bc.yaml

# Check training curves in W&B/TensorBoard
# Verify action MSE < 0.2 on validation set
```

### Phase 3 Verification
```bash
# Run environment sanity checks
uv run pytest tests/test_env.py -v

# Manual episode test
uv run python -c "
from soaring_rl.envs import SoaringEnv
env = SoaringEnv()
obs, _ = env.reset()
for _ in range(100):
    obs, r, done, trunc, info = env.step(env.action_space.sample())
    if done: break
print('Episode completed successfully')
"
```

### Phase 4 Verification
```bash
# Train RL with IL initialization
uv run python scripts/train_rl.py --config configs/ppo.yaml --il-checkpoint checkpoints/bc/best.pt

# Monitor training in TensorBoard
tensorboard --logdir tensorboard_logs/
```

### Phase 5 Verification
```bash
# Full evaluation
uv run python scripts/evaluate.py --checkpoint checkpoints/ppo/best.pt

# Generate comparison report
uv run python scripts/evaluate.py --compare bc,ppo --output results/comparison.json
```

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| 348 flights insufficient | Data augmentation (trajectory perturbation, thermal variation) |
| No stick input in data | Derive actions from kinematics (bank from turn_rate) |
| Sim-to-real gap | Calibrate thermals to WeGlide stats, domain randomization |
| IL forgetting during RL | Low LR (3e-5), gradual unfreezing, IL regularization |
| Long training time | Curriculum learning, 8 parallel envs |

---

## Implementation Order

1. **`soaring_rl/data/`** - Data pipeline (loader, preprocessing, dataset)
2. **`soaring_rl/models/lstm_policy.py`** - LSTM architecture
3. **`soaring_rl/imitation/bc_trainer.py`** - BC training
4. **`soaring_rl/envs/`** - Environment (dynamics, thermals, task)
5. **`soaring_rl/rl/ppo_trainer.py`** - PPO with IL init
6. **`soaring_rl/evaluation/`** - Metrics and ablations
7. **`scripts/`** - Training and evaluation scripts
