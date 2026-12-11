#!/usr/bin/env python3
"""
Train PPO policy with imitation learning initialization.

Usage:
    uv run python scripts/train_rl.py
    uv run python scripts/train_rl.py --bc-checkpoint checkpoints/bc/best_model.pt
    uv run python scripts/train_rl.py --timesteps 5000000 --n-envs 8
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from soaring_rl.envs import SoaringEnv, CurriculumSoaringEnv
from soaring_rl.rl import PPOTrainer
from soaring_rl.rl.curriculum import CurriculumManager, CurriculumLevel


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO policy with IL initialization"
    )

    # Model arguments
    parser.add_argument(
        "--bc-checkpoint",
        type=str,
        default="checkpoints/bc/best_model.pt",
        help="Path to BC model checkpoint for initialization",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=256,
        help="LSTM hidden size",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
        help="Number of LSTM layers",
    )

    # Training arguments
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1_000_000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=16,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-5,
        help="Learning rate (lower for fine-tuning)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=8192,
        help="Steps per environment per update",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=5,
        help="Number of epochs per update",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.995,
        help="Discount factor",
    )
    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.1,
        help="PPO clip range",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.005,
        help="Entropy coefficient",
    )

    # Environment arguments
    parser.add_argument(
        "--task-distance",
        type=float,
        default=50.0,
        help="Task distance in km",
    )
    parser.add_argument(
        "--thermal-density",
        type=float,
        default=0.3,
        help="Thermal density (thermals per km²)",
    )
    parser.add_argument(
        "--wind-speed",
        type=float,
        default=5.0,
        help="Mean wind speed (m/s)",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="energy",
        choices=["energy", "legacy"],
        help="Reward: 'energy' (potential-based, rewards climbing) or 'legacy' (original)",
    )
    parser.add_argument(
        "--encoder-dropout",
        type=float,
        default=0.0,
        help="Dropout in the policy encoder/LSTM. Keep 0 for PPO: dropout makes the "
             "update-time log-probs differ from the rollout-time ones",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Enable curriculum learning",
    )
    parser.add_argument(
        "--curriculum-level",
        type=str,
        default="easy",
        choices=["easy", "medium", "hard", "expert"],
        help="Starting curriculum level",
    )

    # Output arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/ppo",
        help="Directory for saving checkpoints",
    )
    parser.add_argument(
        "--tensorboard-log",
        type=str,
        default="tensorboard_logs/ppo",
        help="TensorBoard log directory",
    )
    parser.add_argument(
        "--normalizer",
        type=str,
        default="checkpoints/bc/normalizer.npz",
        help="Path to IL normalizer for observation scaling",
    )
    parser.add_argument(
        "--no-normalizer",
        action="store_true",
        help="Disable observation normalization",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cuda, or cpu",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="Verbosity level: 0=minimal, 1=normal, 2=detailed (show update epochs)",
    )

    # Evaluation arguments
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10_000,
        help="Evaluation frequency (timesteps)",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=50_000,
        help="Checkpoint save frequency (timesteps)",
    )
    parser.add_argument(
        "--no-bc",
        action="store_true",
        help="Train from scratch without BC initialization",
    )

    args = parser.parse_args()

    # Check BC checkpoint
    bc_checkpoint = None
    if not args.no_bc:
        bc_path = Path(args.bc_checkpoint)
        if bc_path.exists():
            bc_checkpoint = str(bc_path)
            print(f"Will initialize from BC checkpoint: {bc_checkpoint}")
        else:
            print(f"Warning: BC checkpoint not found: {bc_path}")
            print("Training from scratch (no IL initialization)")

    print("=" * 60)
    print("Soaring-RL: PPO Training")
    print("=" * 60)

    # Device info
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create base environment and curriculum manager
    curriculum = None
    if args.curriculum:
        print(f"\nCurriculum learning enabled, starting at: {args.curriculum_level}")

        # Create curriculum manager
        curriculum = CurriculumManager()

        # Find starting level index
        level_names = [level.name for level in curriculum.levels]
        if args.curriculum_level in level_names:
            curriculum.current_level_idx = level_names.index(args.curriculum_level)

        # Create env with curriculum config
        config = curriculum.get_env_config()
        env = SoaringEnv(
            task_distance_km=config['task_distance_km'],
            thermal_density=config['thermal_density'],
            wind_speed=config['wind_speed'],
            max_time=config['max_time'],
            reward_mode=args.reward_mode,
        )
    else:
        env = SoaringEnv(
            task_distance_km=args.task_distance,
            thermal_density=args.thermal_density,
            wind_speed=args.wind_speed,
            reward_mode=args.reward_mode,
        )

    print(f"\nEnvironment config:")
    print(f"  Task distance: {env.task_distance_km} km")
    print(f"  Thermal density: {env.thermal_density}")
    print(f"  Wind speed: {env.wind_speed} m/s")
    if curriculum:
        print(f"  Curriculum level: {curriculum.current_level.name}")

    # Normalizer (use IL stats if available)
    normalizer_path = None
    if not args.no_normalizer:
        norm_path = Path(args.normalizer)
        if norm_path.exists():
            normalizer_path = str(norm_path)
            print(f"\nUsing normalizer: {normalizer_path}")
        else:
            print(f"\nWarning: normalizer not found: {norm_path} (running unnormalized)")

    # Create trainer
    print(f"\nCreating PPO trainer...")
    trainer = PPOTrainer(
        env=env,
        bc_checkpoint=bc_checkpoint,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        encoder_dropout=args.encoder_dropout,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        n_envs=args.n_envs,
        device=device,
        tensorboard_log=args.tensorboard_log,
        checkpoint_dir=args.checkpoint_dir,
        normalizer_path=normalizer_path,
        curriculum=curriculum,
        seed=args.seed,
        verbose=args.verbose,
    )

    print(f"\nTraining config:")
    print(f"  Total timesteps: {args.timesteps:,}")
    print(f"  Parallel environments: {args.n_envs}")
    print(f"  Steps per env: {args.n_steps}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Checkpoint dir: {args.checkpoint_dir}")

    # Train
    print("\n" + "-" * 60)
    trainer.train(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
    )

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    metrics = trainer.evaluate(n_episodes=50)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best model saved to: {args.checkpoint_dir}/best_model.zip")
    print(f"Final model saved to: {args.checkpoint_dir}/final_model.zip")
    print("=" * 60)


if __name__ == "__main__":
    main()
