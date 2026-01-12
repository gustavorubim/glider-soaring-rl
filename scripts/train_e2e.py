#!/usr/bin/env python3
"""
End-to-end training pipeline: IL (Behavioral Cloning) -> RL (PPO).

This script runs the complete training pipeline:
1. Train BC model on expert flight data
2. Use BC model to initialize PPO policy
3. Train PPO with curriculum learning for 10M steps

Usage:
    uv run python scripts/train_e2e.py
    uv run python scripts/train_e2e.py --il-epochs 50 --rl-timesteps 5000000
    uv run python scripts/train_e2e.py --skip-il  # Skip IL if BC model exists
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from soaring_rl.data.loader import FlightDataLoader
from soaring_rl.data.splits import create_splits_from_db, save_splits, load_splits, get_split_statistics
from soaring_rl.data.dataset import SoaringSequenceDataset
from soaring_rl.models.lstm_policy import LSTMPolicy
from soaring_rl.imitation.bc_trainer import BCTrainer
from soaring_rl.envs import SoaringEnv
from soaring_rl.rl import PPOTrainer
from soaring_rl.rl.curriculum import CurriculumManager


def train_il(args) -> dict:
    """
    Stage 1: Train Behavioral Cloning model.

    Returns:
        dict with paths to best_model.pt and normalizer.npz
    """
    print("\n" + "=" * 70)
    print("STAGE 1: IMITATION LEARNING (Behavioral Cloning)")
    print("=" * 70)

    # Verify database exists
    if not Path(args.db).exists():
        print(f"Error: Database not found: {args.db}")
        print("Run 'uv run python data.py download --airports seminole zephyrhills' first")
        sys.exit(1)

    # Create checkpoint directory
    bc_dir = Path(args.bc_checkpoint_dir)
    bc_dir.mkdir(parents=True, exist_ok=True)

    # Create or load splits
    splits_path = bc_dir / "splits.json"
    if splits_path.exists():
        print(f"\nLoading existing splits from: {splits_path}")
        splits = load_splits(str(splits_path))
    else:
        print(f"\nCreating train/val/test splits from: {args.db}")
        splits = create_splits_from_db(
            db_path=args.db,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42,
            min_fixes=100,
        )
        save_splits(splits, str(splits_path))
        print(f"Saved splits to: {splits_path}")

    # Get split statistics
    print("\nSplit statistics:")
    stats = get_split_statistics(splits, args.db)
    for split_name, split_stats in stats.items():
        print(f"  {split_name}: {split_stats['n_flights']} flights, "
              f"{split_stats['total_fixes']:,} fixes, "
              f"{split_stats['total_thermals']} thermals")

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = SoaringSequenceDataset(
        flight_ids=splits.train_ids,
        db_path=args.db,
        seq_len=args.il_seq_len,
        stride=args.il_stride,
        augment=args.il_augment,
    )
    print(f"  Train: {len(train_dataset)} sequences")

    val_dataset = SoaringSequenceDataset(
        flight_ids=splits.val_ids,
        db_path=args.db,
        seq_len=args.il_seq_len,
        stride=args.il_stride,
        normalizer=train_dataset.get_normalizer(),
        augment=False,
    )
    print(f"  Val: {len(val_dataset)} sequences")

    # Save normalizer (will be used by RL)
    normalizer_path = bc_dir / "normalizer.npz"
    train_dataset.get_normalizer().save(str(normalizer_path))
    print(f"  Saved normalizer to: {normalizer_path}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.il_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.il_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Create model
    print("\nCreating LSTM policy...")
    model = LSTMPolicy(
        state_dim=train_dataset.state_dim,
        action_dim=train_dataset.action_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=0.1,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  Architecture: {args.hidden_size} hidden, {args.num_layers} layers")

    # Create trainer
    trainer = BCTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.il_lr,
        weight_decay=1e-5,
        bank_weight=1.0,
        pitch_weight=0.5,
        smoothness_weight=0.01,
        gradient_clip=1.0,
        device=args.device,
        checkpoint_dir=str(bc_dir),
        tensorboard_log=args.il_tensorboard_log,
    )

    # Train
    print("\nStarting IL training...")
    print(f"  Epochs: {args.il_epochs}")
    print(f"  Batch size: {args.il_batch_size}")
    print(f"  Learning rate: {args.il_lr}")
    print("-" * 70)

    start_time = time.time()
    history = trainer.train(
        epochs=args.il_epochs,
        early_stopping_patience=args.il_early_stopping,
        log_interval=100,
        save_every=10,
    )
    il_time = time.time() - start_time

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_dataset = SoaringSequenceDataset(
        flight_ids=splits.test_ids,
        db_path=args.db,
        seq_len=args.il_seq_len,
        stride=args.il_stride,
        normalizer=train_dataset.get_normalizer(),
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.il_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Load best model for evaluation
    best_model_path = bc_dir / "best_model.pt"
    trainer.load_checkpoint(str(best_model_path))
    test_metrics = trainer.evaluate(test_loader)

    print(f"\nIL Test Results:")
    print(test_metrics)
    print(f"\nIL training completed in {il_time / 60:.1f} minutes")

    # Save IL results
    il_results = {
        'stage': 'IL',
        'training_time_seconds': il_time,
        'best_val_loss': history['best_val_loss'],
        'test_metrics': test_metrics.to_dict(),
        'epochs_trained': len(history['train_history']),
    }

    return {
        'bc_model_path': str(best_model_path),
        'normalizer_path': str(normalizer_path),
        'results': il_results,
    }


def train_rl(args, bc_model_path: str, normalizer_path: str) -> dict:
    """
    Stage 2: Train PPO with BC initialization.

    Args:
        bc_model_path: Path to BC model checkpoint
        normalizer_path: Path to normalizer

    Returns:
        dict with training results
    """
    print("\n" + "=" * 70)
    print("STAGE 2: REINFORCEMENT LEARNING (PPO with BC initialization)")
    print("=" * 70)

    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create curriculum manager
    print(f"\nCurriculum learning enabled, starting at: {args.rl_curriculum_level}")
    curriculum = CurriculumManager()

    # Find starting level index
    level_names = [level.name for level in curriculum.levels]
    if args.rl_curriculum_level in level_names:
        curriculum.current_level_idx = level_names.index(args.rl_curriculum_level)

    # Create env with curriculum config
    config = curriculum.get_env_config()
    env = SoaringEnv(
        task_distance_km=config['task_distance_km'],
        thermal_density=config['thermal_density'],
        wind_speed=config['wind_speed'],
    )

    print(f"\nEnvironment config:")
    print(f"  Task distance: {config['task_distance_km']} km")
    print(f"  Thermal density: {config['thermal_density']}")
    print(f"  Wind speed: {config['wind_speed']} m/s")
    print(f"  Curriculum level: {curriculum.current_level.name}")

    # Verify BC model exists
    if not Path(bc_model_path).exists():
        print(f"Error: BC model not found: {bc_model_path}")
        sys.exit(1)
    print(f"\nInitializing from BC model: {bc_model_path}")

    # Verify normalizer exists
    if not Path(normalizer_path).exists():
        print(f"Warning: Normalizer not found: {normalizer_path}")
        normalizer_path = None
    else:
        print(f"Using normalizer: {normalizer_path}")

    # Create PPO trainer
    print(f"\nCreating PPO trainer...")
    trainer = PPOTrainer(
        env=env,
        bc_checkpoint=bc_model_path,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        learning_rate=args.rl_lr,
        n_steps=args.rl_n_steps,
        batch_size=args.rl_batch_size,
        n_epochs=args.rl_n_epochs,
        gamma=args.rl_gamma,
        clip_range=args.rl_clip_range,
        ent_coef=args.rl_ent_coef,
        n_envs=args.rl_n_envs,
        device=device,
        tensorboard_log=args.rl_tensorboard_log,
        checkpoint_dir=args.rl_checkpoint_dir,
        normalizer_path=normalizer_path,
        curriculum=curriculum,
        seed=args.seed,
        verbose=args.verbose,
    )

    print(f"\nTraining config:")
    print(f"  Total timesteps: {args.rl_timesteps:,}")
    print(f"  Parallel environments: {args.rl_n_envs}")
    print(f"  Steps per env: {args.rl_n_steps}")
    print(f"  Batch size: {args.rl_batch_size}")
    print(f"  Learning rate: {args.rl_lr}")
    print(f"  Checkpoint dir: {args.rl_checkpoint_dir}")

    # Train
    print("\n" + "-" * 70)
    start_time = time.time()
    trainer.train(
        total_timesteps=args.rl_timesteps,
        eval_freq=args.rl_eval_freq,
        save_freq=args.rl_save_freq,
    )
    rl_time = time.time() - start_time

    # Final evaluation
    metrics = None
    if args.rl_final_eval_episodes > 0:
        print("\n" + "=" * 70)
        print("Final Evaluation")
        print("=" * 70)
        metrics = trainer.evaluate(n_episodes=args.rl_final_eval_episodes)
    else:
        print("\nSkipping final evaluation (rl_final_eval_episodes <= 0)")

    print(f"\nRL training completed in {rl_time / 3600:.1f} hours")

    return {
        'stage': 'RL',
        'training_time_seconds': rl_time,
        'final_metrics': metrics,
        'timesteps_trained': args.rl_timesteps,
    }


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end training: IL -> RL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # General arguments
    parser.add_argument("--db", type=str, default="fl_weglide.sqlite",
                        help="Path to SQLite database")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, cuda, or cpu")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2],
                        help="Verbosity level")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader workers")

    # Model architecture (shared between IL and RL)
    parser.add_argument("--hidden-size", type=int, default=256,
                        help="LSTM hidden size")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="Number of LSTM layers")

    # IL arguments
    parser.add_argument("--skip-il", action="store_true",
                        help="Skip IL training if BC model exists")
    parser.add_argument("--il-epochs", type=int, default=100,
                        help="IL training epochs")
    parser.add_argument("--il-batch-size", type=int, default=64,
                        help="IL batch size")
    parser.add_argument("--il-lr", type=float, default=1e-4,
                        help="IL learning rate")
    parser.add_argument("--il-seq-len", type=int, default=64,
                        help="IL sequence length")
    parser.add_argument("--il-stride", type=int, default=16,
                        help="IL stride between sequences")
    parser.add_argument("--il-early-stopping", type=int, default=10,
                        help="IL early stopping patience")
    parser.add_argument("--il-augment", action="store_true",
                        help="Enable IL data augmentation")
    parser.add_argument("--bc-checkpoint-dir", type=str, default="checkpoints/bc",
                        help="BC checkpoint directory")
    parser.add_argument("--il-tensorboard-log", type=str, default="tensorboard_logs/bc",
                        help="IL TensorBoard log directory")

    # RL arguments
    parser.add_argument("--rl-timesteps", type=int, default=100_000_000,
                        help="RL total training timesteps")
    parser.add_argument("--rl-n-envs", type=int, default=16,
                        help="RL parallel environments")
    parser.add_argument("--rl-lr", type=float, default=3e-5,
                        help="RL learning rate")
    parser.add_argument("--rl-batch-size", type=int, default=256,
                        help="RL batch size")
    parser.add_argument("--rl-n-steps", type=int, default=8192,
                        help="RL steps per env per update")
    parser.add_argument("--rl-n-epochs", type=int, default=5,
                        help="RL epochs per update")
    parser.add_argument("--rl-gamma", type=float, default=0.995,
                        help="RL discount factor")
    parser.add_argument("--rl-clip-range", type=float, default=0.1,
                        help="RL PPO clip range")
    parser.add_argument("--rl-ent-coef", type=float, default=0.005,
                        help="RL entropy coefficient")
    parser.add_argument("--rl-curriculum-level", type=str, default="easy",
                        choices=["easy", "medium", "hard", "expert"],
                        help="RL starting curriculum level")
    parser.add_argument("--rl-checkpoint-dir", type=str, default="checkpoints/ppo",
                        help="RL checkpoint directory")
    parser.add_argument("--rl-tensorboard-log", type=str, default="tensorboard_logs/ppo",
                        help="RL TensorBoard log directory")
    parser.add_argument("--rl-eval-freq", type=int, default=50_000,
                        help="RL evaluation frequency (timesteps)")
    parser.add_argument("--rl-save-freq", type=int, default=100_000,
                        help="RL checkpoint save frequency (timesteps)")
    parser.add_argument("--rl-final-eval-episodes", type=int, default=50,
                        help="Episodes for final evaluation (0 to skip)")
    parser.add_argument("--rl-verbose", type=int, default=2, choices=[0, 1, 2],
                        help="RL verbosity level")

    args = parser.parse_args()

    # Print banner
    print("=" * 70)
    print("SOARING-RL: END-TO-END TRAINING PIPELINE")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {args.device}")

    total_start = time.time()
    results = {'start_time': datetime.now().isoformat()}

    # Stage 1: IL
    bc_model_path = Path(args.bc_checkpoint_dir) / "best_model.pt"
    normalizer_path = Path(args.bc_checkpoint_dir) / "normalizer.npz"

    if args.skip_il and bc_model_path.exists() and normalizer_path.exists():
        print("\n[Skipping IL] Using existing BC model and normalizer")
        print(f"  BC model: {bc_model_path}")
        print(f"  Normalizer: {normalizer_path}")
        il_results = {'stage': 'IL', 'skipped': True}
    else:
        il_output = train_il(args)
        bc_model_path = il_output['bc_model_path']
        normalizer_path = il_output['normalizer_path']
        il_results = il_output['results']

    results['il'] = il_results

    # Stage 2: RL
    rl_results = train_rl(args, str(bc_model_path), str(normalizer_path))
    results['rl'] = rl_results

    # Summary
    total_time = time.time() - total_start
    results['total_time_seconds'] = total_time
    results['end_time'] = datetime.now().isoformat()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Total time: {total_time / 3600:.1f} hours")
    print(f"\nArtifacts:")
    print(f"  BC model: {bc_model_path}")
    print(f"  Normalizer: {normalizer_path}")
    print(f"  PPO best model: {args.rl_checkpoint_dir}/best_model.zip")
    print(f"  PPO final model: {args.rl_checkpoint_dir}/final_model.zip")
    print(f"\nTensorBoard logs:")
    print(f"  IL: {args.il_tensorboard_log}")
    print(f"  RL: {args.rl_tensorboard_log}")

    # Save combined results
    results_path = Path(args.rl_checkpoint_dir) / "e2e_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")

    print("\n" + "=" * 70)
    print("To monitor training:")
    print(f"  uv run tensorboard --logdir tensorboard_logs")
    print("\nTo evaluate the trained agent:")
    print(f"  uv run python scripts/diagnostics.py --video-only --video-steps 3000")
    print("=" * 70)


if __name__ == "__main__":
    main()
