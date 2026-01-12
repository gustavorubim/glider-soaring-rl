#!/usr/bin/env python3
"""
Train thermal prediction U-Net model.

Trains a U-Net to predict thermal probability heatmaps from ERA5 weather data,
using detected thermals from WeGlide flights as ground truth.

Usage:
    uv run python scripts/train_thermal_pred.py
    uv run python scripts/train_thermal_pred.py --epochs 100 --batch-size 32
    uv run python scripts/train_thermal_pred.py --model-type small --lr 1e-3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from thermal_prediction.data.dataset import (
    ThermalPredictionDataset,
    WeatherNormalizer,
    create_splits,
    save_splits,
    load_splits,
)
from thermal_prediction.data.thermal_loader import ThermalLoader
from thermal_prediction.models.unet import ThermalUNet, ThermalUNetSmall, SimpleCNN
from thermal_prediction.models.losses import CombinedLoss, FocalLoss, DiceLoss
from thermal_prediction.training.trainer import ThermalTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train thermal prediction model"
    )

    # Data arguments
    parser.add_argument(
        "--db",
        type=str,
        default="fl_weglide.sqlite",
        help="Path to thermal database",
    )
    parser.add_argument(
        "--weather-dir",
        type=str,
        default="weather_data/era5",
        help="Directory containing ERA5 files",
    )
    parser.add_argument(
        "--splits-file",
        type=str,
        default=None,
        help="Path to splits JSON file (created if not exists)",
    )

    # Model arguments
    parser.add_argument(
        "--model-type",
        type=str,
        default="unet",
        choices=["unet", "small", "cnn"],
        help="Model architecture (default: unet)",
    )
    parser.add_argument(
        "--base-features",
        type=int,
        default=32,
        help="Base feature count for U-Net (default: 32)",
    )
    parser.add_argument(
        "--num-levels",
        type=int,
        default=2,
        help="Number of U-Net levels (default: 2)",
    )

    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Weight decay (default: 1e-5)",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=15,
        help="Early stopping patience (default: 15)",
    )

    # Loss arguments
    parser.add_argument(
        "--focal-weight",
        type=float,
        default=0.5,
        help="Weight for Focal Loss (default: 0.5)",
    )
    parser.add_argument(
        "--dice-weight",
        type=float,
        default=0.5,
        help="Weight for Dice Loss (default: 0.5)",
    )
    parser.add_argument(
        "--focal-alpha",
        type=float,
        default=0.25,
        help="Focal Loss alpha (default: 0.25)",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal Loss gamma (default: 2.0)",
    )

    # Output arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/thermal_pred",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=str,
        default="tensorboard_logs/thermal_pred",
        help="TensorBoard directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (auto, cuda, cpu)",
    )

    args = parser.parse_args()

    # Check paths exist
    if not Path(args.db).exists():
        logger.error(f"Database not found: {args.db}")
        sys.exit(1)

    weather_dir = Path(args.weather_dir)
    if not weather_dir.exists():
        logger.error(f"Weather directory not found: {args.weather_dir}")
        logger.error("Run 'uv run python scripts/download_weather.py' first.")
        sys.exit(1)

    # Get available dates (dates with both thermals and weather)
    logger.info("Loading thermal data...")
    thermal_loader = ThermalLoader(args.db)
    thermal_dates = set(thermal_loader.get_unique_dates())

    # Get dates with weather files
    weather_files = list(weather_dir.glob("era5_*.nc"))
    weather_dates = {f.stem.replace("era5_", "") for f in weather_files}

    # Intersection
    available_dates = sorted(thermal_dates & weather_dates)
    logger.info(f"Dates with thermals: {len(thermal_dates)}")
    logger.info(f"Dates with weather: {len(weather_dates)}")
    logger.info(f"Available dates: {len(available_dates)}")

    if len(available_dates) < 10:
        logger.error("Not enough data! Need at least 10 dates with both thermals and weather.")
        logger.error("Run 'uv run python scripts/download_weather.py' to download more weather data.")
        sys.exit(1)

    # Create or load splits
    splits_file = args.splits_file or str(Path(args.checkpoint_dir) / "splits.json")
    splits_path = Path(splits_file)

    if splits_path.exists():
        logger.info(f"Loading splits from {splits_file}")
        train_dates, val_dates, test_dates = load_splits(splits_file)
        # Filter to available dates
        train_dates = [d for d in train_dates if d in available_dates]
        val_dates = [d for d in val_dates if d in available_dates]
        test_dates = [d for d in test_dates if d in available_dates]
    else:
        logger.info("Creating new splits...")
        train_dates, val_dates, test_dates = create_splits(available_dates)
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        save_splits(train_dates, val_dates, test_dates, splits_file)
        logger.info(f"Saved splits to {splits_file}")

    logger.info(f"Train dates: {len(train_dates)}")
    logger.info(f"Val dates: {len(val_dates)}")
    logger.info(f"Test dates: {len(test_dates)}")

    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = ThermalPredictionDataset(
        weather_dir=args.weather_dir,
        db_path=args.db,
        dates=train_dates,
    )

    # Get normalizer from training data
    logger.info("Computing normalization statistics...")
    normalizer = train_dataset.get_normalizer()

    # Save normalizer
    normalizer_path = Path(args.checkpoint_dir) / "normalizer.npz"
    normalizer_path.parent.mkdir(parents=True, exist_ok=True)
    normalizer.save(str(normalizer_path))
    logger.info(f"Saved normalizer to {normalizer_path}")

    val_dataset = ThermalPredictionDataset(
        weather_dir=args.weather_dir,
        db_path=args.db,
        dates=val_dates,
        normalizer=normalizer,
    )

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Input channels: {train_dataset.n_channels}")
    logger.info(f"Grid shape: {train_dataset.grid_shape}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for debugging, increase for performance
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Create model
    logger.info(f"Creating {args.model_type} model...")
    if args.model_type == "unet":
        model = ThermalUNet(
            in_channels=train_dataset.n_channels,
            out_channels=1,
            base_features=args.base_features,
            num_levels=args.num_levels,
        )
    elif args.model_type == "small":
        model = ThermalUNetSmall(
            in_channels=train_dataset.n_channels,
            out_channels=1,
            features=args.base_features,
        )
    elif args.model_type == "cnn":
        model = SimpleCNN(
            in_channels=train_dataset.n_channels,
            out_channels=1,
            features=args.base_features,
        )

    # Log model info
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    # Create loss function
    criterion = CombinedLoss(
        focal_weight=args.focal_weight,
        dice_weight=args.dice_weight,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    )

    # Create trainer
    trainer = ThermalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        lr=args.lr,
        weight_decay=args.weight_decay,
        checkpoint_dir=args.checkpoint_dir,
        tensorboard_dir=args.tensorboard_dir,
        device=args.device,
        early_stopping_patience=args.early_stopping,
    )

    # Train
    logger.info("Starting training...")
    logger.info("-" * 50)
    history = trainer.train(epochs=args.epochs)

    # Evaluate on test set
    if test_dates:
        logger.info("-" * 50)
        logger.info("Evaluating on test set...")
        test_dataset = ThermalPredictionDataset(
            weather_dir=args.weather_dir,
            db_path=args.db,
            dates=test_dates,
            normalizer=normalizer,
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
        test_metrics = trainer.evaluate(test_loader)
        logger.info(f"Test metrics: {test_metrics}")

        # Save test metrics
        with open(Path(args.checkpoint_dir) / "test_metrics.json", "w") as f:
            json.dump(test_metrics, f, indent=2)

    logger.info("-" * 50)
    logger.info("Training complete!")
    logger.info(f"Best validation loss: {trainer.best_val_loss:.6f}")
    logger.info(f"Checkpoints: {args.checkpoint_dir}")
    logger.info(f"TensorBoard: {args.tensorboard_dir}")


if __name__ == "__main__":
    main()
