# Training Guide

Complete guide to training the soaring glider agent from data collection to evaluation.

---

## Overview

The training pipeline has three stages:
1. **Data Collection** - Download real glider flights from WeGlide
2. **Imitation Learning (BC)** - Learn from expert pilots
3. **Reinforcement Learning (PPO)** - Fine-tune with curriculum learning

---

## Prerequisites

```bash
# Install dependencies
uv sync --dev

# Verify installation
uv run pytest
```

---

## Stage 1: Data Collection

### Download Flights from WeGlide

```bash
# Download flights from Florida airports
uv run python data.py download --airports seminole zephyrhills

# Check download status
uv run python data.py status
```

This populates `fl_weglide.sqlite` with:
- Flight metadata and GPS tracks
- Detected thermals with circle fitting
- ~348 flights, ~1,500 thermals

### Export for Visualization (Optional)

```bash
# Export flights to JSON for 3D viewer
uv run python data.py export --all

# Start visualization server
uv run python viz/server.py
# Open http://localhost:8000
```

---

## Stage 2: Imitation Learning (Behavioral Cloning)

Train an LSTM policy to imitate expert pilots.

### Train BC Model

```bash
# Standard training
uv run python scripts/train_il.py --epochs 100 --batch-size 64

# With custom parameters
uv run python scripts/train_il.py --epochs 150 --batch-size 128 --lr 1e-4 --hidden-size 256 --num-layers 2
```

### Outputs

```
checkpoints/bc/
├── best_model.pt      # Best BC policy weights
├── normalizer.npz     # Observation normalization stats
└── training_log.json  # Training metrics
```

### Evaluate BC Model

```bash
# Generate IL diagnostics
uv run python scripts/diagnostics.py --il-only
```

**Expected Results:**
- Action correlation: >95%
- Action MAE: <2%
- Smoothness: >0.95

---

## Stage 3: Reinforcement Learning (PPO)

Fine-tune the BC policy using RecurrentPPO with curriculum learning.

### Train PPO (Recommended)

```bash
# Full training with BC initialization (recommended)
uv run python scripts/train_rl.py --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --timesteps 5000000 --n-envs 16
```

### Training Options

```bash
# Quick test run
uv run python scripts/train_rl.py --timesteps 100000 --verbose 2

# Train from scratch (no BC, slower convergence)
uv run python scripts/train_rl.py --no-bc --timesteps 10000000

# With curriculum learning (auto-advances difficulty)
uv run python scripts/train_rl.py --curriculum --curriculum-level easy

# Specify GPU
uv run python scripts/train_rl.py --device cuda

# Resume from checkpoint
uv run python scripts/train_rl.py --resume checkpoints/ppo/ppo_soaring_1600000_steps.zip --timesteps 5000000
```

### Full Command Reference

All available options:

| Option | Default | Description |
|--------|---------|-------------|
| `--bc-checkpoint` | checkpoints/bc/best_model.pt | BC policy for initialization |
| `--normalizer` | checkpoints/bc/normalizer.npz | Observation normalization |
| `--timesteps` | 1000000 | Total training steps |
| `--n-envs` | 4 | Parallel environments |
| `--learning-rate` | 3e-5 | Learning rate |
| `--batch-size` | 256 | Minibatch size |
| `--n-steps` | 8192 | Steps per env per update |
| `--gamma` | 0.995 | Discount factor |
| `--clip-range` | 0.1 | PPO clip range |
| `--ent-coef` | 0.005 | Entropy coefficient |
| `--curriculum` | False | Enable curriculum learning |
| `--curriculum-level` | easy | Starting curriculum level |
| `--device` | cuda | Device (cuda/cpu) |
| `--verbose` | 1 | Logging level (0-2) |

Example with all options:

```bash
uv run python scripts/train_rl.py --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --timesteps 10000000 --n-envs 16 --learning-rate 3e-5 --batch-size 256 --curriculum --curriculum-level easy --device cuda --verbose 1
```

### Monitor Training

```bash
# Launch TensorBoard
uv run tensorboard --logdir tensorboard_logs/ppo

# View in browser: http://localhost:6006
```

**Key Metrics to Watch:**
- `rollout/ep_rew_mean` - Episode reward (should increase)
- `rollout/ep_len_mean` - Episode length (longer = better survival)
- `train/entropy_loss` - Exploration (should decrease slowly)
- `train/policy_loss` - Policy improvement

### Outputs

```
checkpoints/ppo/
├── best_model.zip                    # Best performing model
├── ppo_soaring_800000_steps.zip      # Periodic checkpoints
├── ppo_soaring_1600000_steps.zip
├── eval_logs/
│   └── evaluations.npz               # Evaluation history

tensorboard_logs/ppo/
└── RecurrentPPO_*/                   # TensorBoard event files
```

---

## Stage 4: Evaluation

### Generate Diagnostics

```bash
# Full diagnostics (IL + RL)
uv run python scripts/diagnostics.py

# RL diagnostics only
uv run python scripts/diagnostics.py --rl-only

# Generate video of trained agent
uv run python scripts/diagnostics.py --video-only --video-steps 3000
```

### Manual Evaluation

```python
from soaring_rl.envs import SoaringEnv
from sb3_contrib import RecurrentPPO

# Load trained model
model = RecurrentPPO.load("checkpoints/ppo/best_model.zip")

# Create environment
env = SoaringEnv(task_distance_km=30, thermal_density=0.4)

# Run episode
obs, info = env.reset()
lstm_states = None
done = False

while not done:
    action, lstm_states = model.predict(obs, state=lstm_states, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(f"Task completed: {info.get('task_complete', False)}")
print(f"Distance covered: {info.get('distance_covered', 0):.1f} km")
```

---

## Curriculum Levels

Training progresses through difficulty levels:

| Level | Distance | Thermals/km² | Wind | Success Threshold |
|-------|----------|--------------|------|-------------------|
| Easy | 15 km | 0.5 | 0.5 m/s | 40% |
| Medium | 30 km | 0.5 | 2.0 m/s | 45% |
| Hard | 60 km | 0.35 | 5.0 m/s | 40% |
| Expert | 100 km | 0.25 | 9.0 m/s | 30% |

---

## Troubleshooting

### Training not converging
- Ensure BC checkpoint is loaded (check logs for "Loaded BC weights")
- Increase thermal reward weight in `soaring_env.py`
- Reduce curriculum starting difficulty

### Low FPS during training
- Use `--n-envs 16` for better GPU utilization
- Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`

### Out of memory
- Reduce `--n-envs` (try 8)
- Reduce `--batch-size` (try 128)

### Agent crashes immediately
- Check starting altitude vs min altitude
- Verify thermal density is reasonable (0.3-0.5)

---

## Quick Start Commands

```bash
# 1. Train BC (if not done)
uv run python scripts/train_il.py --epochs 100

# 2. Train PPO with BC init
uv run python scripts/train_rl.py --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --timesteps 5000000 --n-envs 16

# 3. Monitor
uv run tensorboard --logdir tensorboard_logs/ppo

# 4. Evaluate
uv run python scripts/diagnostics.py --video-only --video-steps 3000
```

---

## Expected Training Timeline

| Milestone | Timesteps | Notes |
|-----------|-----------|-------|
| BC baseline | 0 | Start from expert policy |
| Easy level mastery | ~500k | >60% success rate |
| Medium level | ~1.5M | 30km tasks |
| Hard level | ~3M | 60km tasks, sparse thermals |
| Expert level | ~5M+ | 100km tasks |

With BC initialization, expect 2-5x faster convergence compared to training from scratch.
