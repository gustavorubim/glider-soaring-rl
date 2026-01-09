#!/usr/bin/env python3
"""
Train an LSTM policy using behavioral cloning on WeGlide flight data.

Usage:
    uv run python scripts/train_il.py
    uv run python scripts/train_il.py --epochs 50 --batch-size 32
    uv run python scripts/train_il.py --db fl_weglide.sqlite --checkpoint-dir checkpoints/bc
"""

import argparse
import json
import sys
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


def main():
    parser = argparse.ArgumentParser(description="Train LSTM policy with behavioral cloning")

    # Data arguments
    parser.add_argument("--db", type=str, default="fl_weglide.sqlite",
                        help="Path to SQLite database")
    parser.add_argument("--splits-file", type=str, default=None,
                        help="Path to pre-computed splits JSON (optional)")
    parser.add_argument("--seq-len", type=int, default=64,
                        help="Sequence length for training")
    parser.add_argument("--stride", type=int, default=16,
                        help="Stride between sequences")

    # Model arguments
    parser.add_argument("--hidden-size", type=int, default=256,
                        help="LSTM hidden size")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5,
                        help="Weight decay")
    parser.add_argument("--gradient-clip", type=float, default=1.0,
                        help="Gradient clipping norm")
    parser.add_argument("--early-stopping", type=int, default=10,
                        help="Early stopping patience")

    # Loss weights
    parser.add_argument("--bank-weight", type=float, default=1.0,
                        help="Weight for bank angle loss")
    parser.add_argument("--pitch-weight", type=float, default=0.5,
                        help="Weight for pitch loss")
    parser.add_argument("--smoothness-weight", type=float, default=0.01,
                        help="Weight for smoothness regularization")

    # Output arguments
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/bc",
                        help="Directory for saving checkpoints")
    parser.add_argument("--tensorboard-log", type=str, default="tensorboard_logs/bc",
                        help="TensorBoard log directory")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, cuda, or cpu")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader workers")

    # Augmentation
    parser.add_argument("--augment", action="store_true",
                        help="Enable data augmentation")

    args = parser.parse_args()

    # Verify database exists
    if not Path(args.db).exists():
        print(f"Error: Database not found: {args.db}")
        print("Run 'uv run python data.py download --airports seminole zephyrhills' first")
        sys.exit(1)

    print("=" * 60)
    print("Soaring-RL: Behavioral Cloning Training")
    print("=" * 60)

    # Create or load splits
    if args.splits_file and Path(args.splits_file).exists():
        print(f"\nLoading splits from: {args.splits_file}")
        splits = load_splits(args.splits_file)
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

        # Save splits for reproducibility
        splits_path = Path(args.checkpoint_dir) / "splits.json"
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        save_splits(splits, str(splits_path))
        print(f"Saved splits to: {splits_path}")

    print(f"\nSplit summary: {splits}")

    # Get split statistics
    print("\nComputing split statistics...")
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
        seq_len=args.seq_len,
        stride=args.stride,
        augment=args.augment,
    )
    print(f"  Train: {len(train_dataset)} samples")

    val_dataset = SoaringSequenceDataset(
        flight_ids=splits.val_ids,
        db_path=args.db,
        seq_len=args.seq_len,
        stride=args.stride,
        normalizer=train_dataset.get_normalizer(),  # Use same normalizer
        augment=False,
    )
    print(f"  Val: {len(val_dataset)} samples")

    # Save normalizer
    normalizer_path = Path(args.checkpoint_dir) / "normalizer.npz"
    train_dataset.get_normalizer().save(str(normalizer_path))
    print(f"  Saved normalizer to: {normalizer_path}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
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
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  Architecture: {args.hidden_size} hidden, {args.num_layers} layers")

    # Create trainer
    trainer = BCTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
        weight_decay=args.weight_decay,
        bank_weight=args.bank_weight,
        pitch_weight=args.pitch_weight,
        smoothness_weight=args.smoothness_weight,
        gradient_clip=args.gradient_clip,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        tensorboard_log=args.tensorboard_log,
    )

    # Train
    print("\nStarting training...")
    print("-" * 60)
    history = trainer.train(
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        log_interval=100,
        save_every=10,
    )

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on test set...")

    test_dataset = SoaringSequenceDataset(
        flight_ids=splits.test_ids,
        db_path=args.db,
        seq_len=args.seq_len,
        stride=args.stride,
        normalizer=train_dataset.get_normalizer(),
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Load best model for evaluation
    best_model_path = Path(args.checkpoint_dir) / "best_model.pt"
    trainer.load_checkpoint(str(best_model_path))

    test_metrics = trainer.evaluate(test_loader)
    print(f"\nTest Results:")
    print(test_metrics)

    # Save results
    results = {
        'args': vars(args),
        'splits': {
            'train': len(splits.train_ids),
            'val': len(splits.val_ids),
            'test': len(splits.test_ids),
        },
        'best_val_loss': history['best_val_loss'],
        'test_metrics': test_metrics.to_dict(),
    }
    results_path = Path(args.checkpoint_dir) / "results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {results_path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best model saved to: {best_model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
