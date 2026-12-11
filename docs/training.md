# Training reference

Command-line options and outputs for every training and evaluation script. For a
step-by-step walkthrough see [training-guide.md](training-guide.md); for how the reward
works see [environment.md](environment.md#reward).

Imitation learning needs `fl_weglide.sqlite` (see [data-pipeline.md](data-pipeline.md)).
PPO does not: it runs on the simulator and only optionally loads the BC checkpoint and
normalizer that are committed under `checkpoints/bc/`.

## Imitation learning (behavioral cloning)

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


## PPO with IL initialization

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

**PPO Training Options** (defaults from `scripts/train_rl.py`):

| Option | Default | Description |
|--------|---------|-------------|
| `--timesteps` | 1000000 | Total training timesteps |
| `--n-envs` | 16 | Number of parallel environments |
| `--lr` | 3e-5 | Learning rate |
| `--batch-size` | 256 | Minibatch size |
| `--n-steps` | 8192 | Steps per environment per rollout |
| `--n-epochs` | 5 | PPO epochs per update |
| `--gamma` | 0.995 | Discount factor |
| `--clip-range` | 0.1 | PPO clip range |
| `--ent-coef` | 0.005 | Entropy coefficient |
| `--reward-mode` | energy | `energy` (potential-based, rewards climbing) or `legacy` (original reward) |
| `--encoder-dropout` | 0.0 | Dropout in policy encoder/LSTM (keep 0 for PPO) |
| `--bc-checkpoint` | checkpoints/bc/best_model.pt | IL checkpoint for initialization |
| `--normalizer` | checkpoints/bc/normalizer.npz | Observation normalizer from IL |
| `--no-bc` | False | Train from scratch (no IL init) |
| `--no-normalizer` | False | Disable observation normalization |
| `--curriculum` | False | Enable curriculum learning |
| `--curriculum-level` | easy | Starting curriculum level |
| `--task-distance` | 50.0 | Triangle leg length (km), without curriculum |
| `--thermal-density` | 0.3 | Thermals per km², without curriculum |
| `--wind-speed` | 5.0 | Wind speed (m/s), without curriculum |
| `--checkpoint-dir` | checkpoints/ppo | Checkpoint directory |
| `--tensorboard-log` | tensorboard_logs/ppo | TensorBoard log directory |
| `--eval-freq` | 10000 | Evaluation frequency (vectorized steps, i.e. × n-envs timesteps) |
| `--save-freq` | 50000 | Checkpoint frequency (vectorized steps) |
| `--device` | auto | auto, cuda or cpu |
| `--seed` | 42 | Random seed |
| `--verbose` | 2 | 0, 1 or 2 (2 prints every update epoch) |

**Outputs:**
- `checkpoints/ppo/best_model.zip` - Best model checkpoint
- `checkpoints/ppo/final_model.zip` - Final model
- `checkpoints/ppo/training_info.json` - Training configuration
- `tensorboard_logs/ppo/` - TensorBoard event files


## TensorBoard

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


## Diagnostics and videos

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
| `--video-steps` | 1800 | Max simulation steps for video recording |
| `--video-frames` | 300 | Number of frames rendered into the video |
| `--video-format` | mp4 | Video format |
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
