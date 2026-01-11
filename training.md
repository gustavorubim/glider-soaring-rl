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

### Option A: End-to-End Training (Recommended)

The `train_e2e.py` script runs the complete pipeline: IL → RL in one command.

```bash
# Full pipeline: IL -> RL with 10M steps (takes several hours)
uv run python scripts/train_e2e.py

# Skip IL if BC model already exists
uv run python scripts/train_e2e.py --skip-il

# Custom timesteps
uv run python scripts/train_e2e.py --rl-timesteps 100000000

# Monitor training
uv run tensorboard --logdir tensorboard_logs
```

#### E2E Script Options

**General Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--db` | fl_weglide.sqlite | Path to SQLite database |
| `--device` | auto | Device: auto, cuda, or cpu |
| `--seed` | 42 | Random seed for reproducibility |
| `--verbose` | 1 | Verbosity level (0-2) |
| `--num-workers` | 4 | DataLoader workers |
| `--hidden-size` | 256 | LSTM hidden size (shared IL/RL) |
| `--num-layers` | 2 | Number of LSTM layers (shared IL/RL) |

**IL (Behavioral Cloning) Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--skip-il` | False | Skip IL if BC model exists |
| `--il-epochs` | 100 | IL training epochs |
| `--il-batch-size` | 64 | IL batch size |
| `--il-lr` | 1e-4 | IL learning rate |
| `--il-seq-len` | 64 | IL sequence length |
| `--il-stride` | 16 | IL stride between sequences |
| `--il-early-stopping` | 10 | IL early stopping patience |
| `--il-augment` | False | Enable IL data augmentation |
| `--bc-checkpoint-dir` | checkpoints/bc | BC checkpoint directory |
| `--il-tensorboard-log` | tensorboard_logs/bc | IL TensorBoard log directory |

**RL (PPO) Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--rl-timesteps` | 10,000,000 | RL total training timesteps |
| `--rl-n-envs` | 16 | RL parallel environments |
| `--rl-lr` | 3e-5 | RL learning rate |
| `--rl-batch-size` | 256 | RL batch size |
| `--rl-n-steps` | 8192 | RL steps per env per update |
| `--rl-n-epochs` | 5 | RL epochs per update |
| `--rl-gamma` | 0.995 | RL discount factor |
| `--rl-clip-range` | 0.1 | RL PPO clip range |
| `--rl-ent-coef` | 0.005 | RL entropy coefficient |
| `--rl-curriculum-level` | easy | Starting curriculum level |
| `--rl-checkpoint-dir` | checkpoints/ppo | RL checkpoint directory |
| `--rl-tensorboard-log` | tensorboard_logs/ppo | RL TensorBoard log directory |
| `--rl-eval-freq` | 50,000 | RL evaluation frequency (timesteps) |
| `--rl-save-freq` | 100,000 | RL checkpoint save frequency |

#### E2E Examples

```bash
# Quick smoke test (2 epochs IL, 10k steps RL)
uv run python scripts/train_e2e.py --il-epochs 2 --rl-timesteps 10000 --rl-n-envs 2

# Full training with 8 envs (less GPU memory)
uv run python scripts/train_e2e.py --rl-n-envs 8 --rl-timesteps 10000000

# Resume from existing BC model, train RL only
uv run python scripts/train_e2e.py --skip-il --rl-timesteps 5000000

# Start curriculum at medium difficulty
uv run python scripts/train_e2e.py --skip-il --rl-curriculum-level medium

# Custom architecture (larger model)
uv run python scripts/train_e2e.py --hidden-size 512 --num-layers 3

# Full customization example
uv run python scripts/train_e2e.py \
    --il-epochs 150 \
    --il-batch-size 128 \
    --rl-timesteps 20000000 \
    --rl-n-envs 16 \
    --rl-lr 1e-5 \
    --rl-ent-coef 0.01 \
    --rl-curriculum-level easy \
    --device cuda \
    --verbose 2
```

#### E2E Output Artifacts

```
checkpoints/
├── bc/
│   ├── best_model.pt          # Best BC policy
│   ├── final_model.pt         # Final BC policy
│   ├── normalizer.npz         # Observation normalization
│   └── splits.json            # Train/val/test split info
│
└── ppo/
    ├── best_model.zip         # Best PPO model
    ├── final_model.zip        # Final PPO model
    ├── e2e_results.json       # Combined training results
    └── ppo_soaring_*_steps.zip  # Periodic checkpoints

tensorboard_logs/
├── bc/                        # IL training metrics
└── ppo/                       # RL training metrics
```

### Option B: Step-by-Step Training

```bash
# 1. Train BC (if not done)
uv run python scripts/train_il.py --epochs 100

# 2. Train PPO with BC init
uv run python scripts/train_rl.py --bc-checkpoint checkpoints/bc/best_model.pt --normalizer checkpoints/bc/normalizer.npz --timesteps 100000000 --n-envs 16 --rl-curriculum-level easy 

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
