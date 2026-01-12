#!/usr/bin/env python3
"""
End-to-end thermal prediction training pipeline.

This script runs the complete pipeline:
1. Download WeGlide flight data for specified airports
2. Detect thermals in the flights
3. Download ERA5 weather data for flight dates
4. Train the thermal prediction model
5. Generate performance metrics and visualizations

Usage:
    # Train on default Florida airports
    uv run python scripts/train_thermal_e2e.py

    # Specify airports
    uv run python scripts/train_thermal_e2e.py --airports seminole zephyrhills

    # Skip data download (use existing data)
    uv run python scripts/train_thermal_e2e.py --skip-download

    # Skip weather download
    uv run python scripts/train_thermal_e2e.py --skip-weather

    # Quick test run
    uv run python scripts/train_thermal_e2e.py --epochs 10 --max-dates 20
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Default Florida airports
DEFAULT_AIRPORTS = ["seminole", "zephyrhills"]


def run_command(cmd: list, description: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a command with logging."""
    logger.info(f"Running: {description}")
    logger.debug(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and check:
        logger.error(f"Command failed: {result.stderr}")
        raise RuntimeError(f"{description} failed")
    return result


def step_download_flights(airports: list, db_path: str, max_flights: int = 500) -> None:
    """Step 1: Download flight data from WeGlide."""
    logger.info("=" * 60)
    logger.info("STEP 1: Downloading flight data from WeGlide")
    logger.info("=" * 60)

    cmd = [
        "uv", "run", "python", "data.py", "download",
        "--airports", *airports,
        "--max-flights", str(max_flights),
        "--db", db_path,
    ]
    run_command(cmd, "Download flights")
    logger.info("Flight download complete!")


def step_verify_thermals(db_path: str) -> dict:
    """Step 2: Verify thermal detection results."""
    logger.info("=" * 60)
    logger.info("STEP 2: Verifying thermal detection")
    logger.info("=" * 60)

    import sqlite3
    conn = sqlite3.connect(db_path)

    # Get counts
    flight_count = conn.execute(
        "SELECT COUNT(*) FROM flights WHERE in_florida = 1"
    ).fetchone()[0]

    thermal_count = conn.execute(
        "SELECT COUNT(*) FROM thermals t JOIN flights f ON t.flight_id = f.flight_id WHERE f.in_florida = 1"
    ).fetchone()[0]

    date_count = conn.execute(
        "SELECT COUNT(DISTINCT date) FROM flights f JOIN thermals t ON f.flight_id = t.flight_id WHERE f.in_florida = 1"
    ).fetchone()[0]

    conn.close()

    stats = {
        "flights": flight_count,
        "thermals": thermal_count,
        "dates": date_count,
    }

    logger.info(f"Florida flights: {flight_count}")
    logger.info(f"Detected thermals: {thermal_count}")
    logger.info(f"Unique dates: {date_count}")

    if thermal_count == 0:
        raise RuntimeError("No thermals detected! Check flight data.")

    return stats


def step_download_weather(
    db_path: str,
    weather_dir: str,
    max_dates: int = None,
    skip_existing: bool = True,
) -> list:
    """Step 3: Download ERA5 weather data."""
    logger.info("=" * 60)
    logger.info("STEP 3: Downloading ERA5 weather data")
    logger.info("=" * 60)

    from thermal_prediction.data.thermal_loader import ThermalLoader
    from thermal_prediction.data.era5_client import ERA5Client

    # Get dates from database
    loader = ThermalLoader(db_path)
    dates = loader.get_unique_dates()
    logger.info(f"Found {len(dates)} unique dates with thermals")

    if max_dates:
        dates = dates[:max_dates]
        logger.info(f"Limited to {max_dates} dates")

    # Initialize client
    client = ERA5Client(output_dir=weather_dir)

    # Check existing
    if skip_existing:
        existing = set(client.get_downloaded_dates())
        dates_to_download = [d for d in dates if d not in existing]
        logger.info(f"Skipping {len(dates) - len(dates_to_download)} existing files")
    else:
        dates_to_download = dates

    if not dates_to_download:
        logger.info("All weather data already downloaded!")
        return dates

    # Download
    logger.info(f"Downloading ERA5 for {len(dates_to_download)} dates...")
    success = 0
    errors = 0

    for i, date in enumerate(dates_to_download):
        logger.info(f"  [{i+1}/{len(dates_to_download)}] {date}...")
        try:
            client.download_day(date, skip_existing=skip_existing)
            success += 1
        except Exception as e:
            logger.warning(f"    Failed: {e}")
            errors += 1

    logger.info(f"Weather download complete: {success} success, {errors} errors")
    return dates


def step_train_model(
    db_path: str,
    weather_dir: str,
    checkpoint_dir: str,
    tensorboard_dir: str,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-4,
    early_stopping: int = 15,
) -> dict:
    """Step 4: Train the thermal prediction model."""
    logger.info("=" * 60)
    logger.info("STEP 4: Training thermal prediction model")
    logger.info("=" * 60)

    import torch
    from torch.utils.data import DataLoader

    from thermal_prediction.data.thermal_loader import ThermalLoader
    from thermal_prediction.data.dataset import (
        ThermalPredictionDataset,
        create_splits,
        save_splits,
    )
    from thermal_prediction.models.unet import ThermalUNet
    from thermal_prediction.models.losses import CombinedLoss
    from thermal_prediction.training.trainer import ThermalTrainer

    # Get available dates
    loader = ThermalLoader(db_path)
    thermal_dates = set(loader.get_unique_dates())

    weather_files = list(Path(weather_dir).glob("era5_*.nc"))
    weather_dates = {f.stem.replace("era5_", "") for f in weather_files}

    available_dates = sorted(thermal_dates & weather_dates)
    logger.info(f"Available dates (with both thermals and weather): {len(available_dates)}")

    if len(available_dates) < 5:
        raise RuntimeError(
            f"Not enough data! Need at least 5 dates, have {len(available_dates)}. "
            "Download more weather data first."
        )

    # Create splits
    train_dates, val_dates, test_dates = create_splits(available_dates)
    logger.info(f"Train: {len(train_dates)}, Val: {len(val_dates)}, Test: {len(test_dates)}")

    # Save splits
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    splits_file = Path(checkpoint_dir) / "splits.json"
    save_splits(train_dates, val_dates, test_dates, str(splits_file))

    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = ThermalPredictionDataset(
        weather_dir=weather_dir,
        db_path=db_path,
        dates=train_dates,
    )

    normalizer = train_dataset.get_normalizer()
    normalizer.save(str(Path(checkpoint_dir) / "normalizer.npz"))

    val_dataset = ThermalPredictionDataset(
        weather_dir=weather_dir,
        db_path=db_path,
        dates=val_dates,
        normalizer=normalizer,
    )

    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Create model
    model = ThermalUNet(
        in_channels=train_dataset.n_channels,
        out_channels=1,
        base_features=32,
        num_levels=2,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    # Create loss and trainer
    criterion = CombinedLoss(focal_weight=0.5, dice_weight=0.5)
    trainer = ThermalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        lr=lr,
        checkpoint_dir=checkpoint_dir,
        tensorboard_dir=tensorboard_dir,
        early_stopping_patience=early_stopping,
    )

    # Train
    logger.info("Starting training...")
    history = trainer.train(epochs=epochs)

    # Evaluate on test set
    test_dataset = ThermalPredictionDataset(
        weather_dir=weather_dir,
        db_path=db_path,
        dates=test_dates,
        normalizer=normalizer,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    test_metrics = trainer.evaluate(test_loader)

    logger.info("Test metrics:")
    for key, value in test_metrics.items():
        logger.info(f"  {key}: {value:.4f}")

    # Save results
    results = {
        "best_val_loss": trainer.best_val_loss,
        "epochs_trained": trainer.current_epoch + 1,
        "test_metrics": test_metrics,
        "splits": {
            "train": len(train_dates),
            "val": len(val_dates),
            "test": len(test_dates),
        },
    }

    with open(Path(checkpoint_dir) / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return {
        "history": history,
        "test_metrics": test_metrics,
        "train_dates": train_dates,
        "val_dates": val_dates,
        "test_dates": test_dates,
        "normalizer": normalizer,
        "model": model,
        "trainer": trainer,
    }


def step_generate_visualizations(
    db_path: str,
    weather_dir: str,
    checkpoint_dir: str,
    output_dir: str,
    train_dates: list,
    test_dates: list,
    normalizer,
    n_samples: int = 5,
) -> None:
    """Step 5: Generate visualizations with ground truth overlay."""
    logger.info("=" * 60)
    logger.info("STEP 5: Generating visualizations")
    logger.info("=" * 60)

    import torch
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from thermal_prediction.inference.predictor import ThermalPredictor
    from thermal_prediction.data.thermal_loader import ThermalLoader
    from thermal_prediction.data.grid_alignment import GridAligner
    from thermal_prediction.viz.heatmap_export import export_prediction_heatmap

    # Create output directory
    viz_dir = Path(output_dir)
    viz_dir.mkdir(parents=True, exist_ok=True)

    # Load predictor
    checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
    normalizer_path = Path(checkpoint_dir) / "normalizer.npz"

    predictor = ThermalPredictor(
        checkpoint=str(checkpoint_path),
        normalizer_path=str(normalizer_path),
    )

    # Load thermal data
    thermal_loader = ThermalLoader(db_path)
    grid_aligner = GridAligner()
    grid_info = grid_aligner.get_grid_info()

    # Custom colormap for predictions (yellow -> red)
    colors_pred = ["#FFFF00", "#FFA500", "#FF4500", "#FF0000"]
    cmap_pred = LinearSegmentedColormap.from_list("thermal", colors_pred)

    def generate_comparison_plot(dates: list, split_name: str, max_plots: int = 5):
        """Generate comparison plots for a set of dates."""
        n_plots = min(len(dates), max_plots)
        if n_plots == 0:
            logger.warning(f"No dates available for {split_name}")
            return

        fig, axes = plt.subplots(n_plots, 3, figsize=(15, 4 * n_plots))
        if n_plots == 1:
            axes = axes.reshape(1, -1)

        for i, date in enumerate(dates[:n_plots]):
            # Get prediction
            try:
                pred_heatmap = predictor.predict_date(date, weather_dir, hour=15)
            except Exception as e:
                logger.warning(f"Failed to predict for {date}: {e}")
                continue

            # Get ground truth thermals
            thermals = thermal_loader.get_thermals_for_date(date)
            gt_heatmap = grid_aligner.create_heatmap(thermals, mode="binary")

            # Export prediction to JSON
            export_prediction_heatmap(
                pred_heatmap,
                str(viz_dir / f"pred_{split_name}_{date}.json"),
                metadata={"date": date, "split": split_name},
            )

            # Plot: Ground Truth | Prediction | Overlay
            ax_gt = axes[i, 0]
            ax_pred = axes[i, 1]
            ax_overlay = axes[i, 2]

            # Ground truth
            im_gt = ax_gt.imshow(
                gt_heatmap,
                origin="lower",
                extent=[
                    grid_info["lon_min"], grid_info["lon_max"],
                    grid_info["lat_min"], grid_info["lat_max"],
                ],
                cmap="Greens",
                vmin=0, vmax=1,
            )
            ax_gt.set_title(f"{date}\nGround Truth ({len(thermals)} thermals)")
            ax_gt.set_xlabel("Longitude")
            ax_gt.set_ylabel("Latitude")

            # Prediction
            im_pred = ax_pred.imshow(
                pred_heatmap,
                origin="lower",
                extent=[
                    grid_info["lon_min"], grid_info["lon_max"],
                    grid_info["lat_min"], grid_info["lat_max"],
                ],
                cmap=cmap_pred,
                vmin=0, vmax=1,
            )
            ax_pred.set_title(f"Prediction\n(max={pred_heatmap.max():.2f})")
            ax_pred.set_xlabel("Longitude")

            # Overlay: prediction as heatmap, ground truth as contours
            ax_overlay.imshow(
                pred_heatmap,
                origin="lower",
                extent=[
                    grid_info["lon_min"], grid_info["lon_max"],
                    grid_info["lat_min"], grid_info["lat_max"],
                ],
                cmap=cmap_pred,
                alpha=0.7,
                vmin=0, vmax=1,
            )
            # Add ground truth contours
            if gt_heatmap.max() > 0:
                ax_overlay.contour(
                    gt_heatmap,
                    levels=[0.5],
                    origin="lower",
                    extent=[
                        grid_info["lon_min"], grid_info["lon_max"],
                        grid_info["lat_min"], grid_info["lat_max"],
                    ],
                    colors=["lime"],
                    linewidths=2,
                )
            ax_overlay.set_title("Overlay\n(green = ground truth)")
            ax_overlay.set_xlabel("Longitude")

        plt.tight_layout()
        plt.savefig(viz_dir / f"comparison_{split_name}.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved comparison plot: {viz_dir}/comparison_{split_name}.png")

    # Generate plots for train and test sets
    generate_comparison_plot(train_dates, "train", n_samples)
    generate_comparison_plot(test_dates, "test", n_samples)

    # Generate summary metrics plot
    generate_metrics_summary(checkpoint_dir, viz_dir)

    logger.info(f"Visualizations saved to: {viz_dir}")


def generate_metrics_summary(checkpoint_dir: str, output_dir: Path) -> None:
    """Generate a summary plot of training metrics."""
    import matplotlib.pyplot as plt

    results_file = Path(checkpoint_dir) / "training_results.json"
    if not results_file.exists():
        logger.warning("No training results file found")
        return

    with open(results_file) as f:
        results = json.load(f)

    # Create summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot 1: Test metrics
    ax1 = axes[0]
    metrics = results.get("test_metrics", {})
    metric_names = ["precision", "recall", "f1", "iou"]
    metric_values = [metrics.get(m, 0) for m in metric_names]
    bars = ax1.bar(metric_names, metric_values, color=["#2ecc71", "#3498db", "#9b59b6", "#e74c3c"])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Score")
    ax1.set_title("Test Set Metrics")
    for bar, val in zip(bars, metric_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    # Plot 2: Confusion matrix style
    ax2 = axes[1]
    tp = metrics.get("tp", 0)
    fp = metrics.get("fp", 0)
    fn = metrics.get("fn", 0)
    tn = metrics.get("tn", 0)
    confusion = np.array([[tn, fp], [fn, tp]])
    im = ax2.imshow(confusion, cmap="Blues")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Pred: No", "Pred: Yes"])
    ax2.set_yticklabels(["Actual: No", "Actual: Yes"])
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f"{confusion[i, j]:,.0f}",
                    ha="center", va="center", color="white" if confusion[i, j] > confusion.max()/2 else "black")
    ax2.set_title("Confusion Matrix (Test Set)")

    # Plot 3: Data splits
    ax3 = axes[2]
    splits = results.get("splits", {})
    sizes = [splits.get("train", 0), splits.get("val", 0), splits.get("test", 0)]
    labels = [f"Train\n({sizes[0]} dates)", f"Val\n({sizes[1]} dates)", f"Test\n({sizes[2]} dates)"]
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    ax3.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax3.set_title("Data Splits")

    plt.suptitle(f"Thermal Prediction Training Summary\nBest Val Loss: {results.get('best_val_loss', 0):.6f}", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "training_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved training summary: {output_dir}/training_summary.png")


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end thermal prediction training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with default airports
  uv run python scripts/train_thermal_e2e.py

  # Specify airports
  uv run python scripts/train_thermal_e2e.py --airports seminole zephyrhills

  # Skip data download (use existing)
  uv run python scripts/train_thermal_e2e.py --skip-download --skip-weather

  # Quick test run
  uv run python scripts/train_thermal_e2e.py --epochs 5 --max-dates 10
        """,
    )

    # Data arguments
    parser.add_argument(
        "--airports",
        type=str,
        nargs="+",
        default=DEFAULT_AIRPORTS,
        help=f"Airports to download data from (default: {DEFAULT_AIRPORTS})",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="fl_weglide.sqlite",
        help="SQLite database path",
    )
    parser.add_argument(
        "--weather-dir",
        type=str,
        default="weather_data/era5",
        help="Directory for ERA5 weather files",
    )
    parser.add_argument(
        "--max-flights",
        type=int,
        default=500,
        help="Maximum flights to download per airport",
    )
    parser.add_argument(
        "--max-dates",
        type=int,
        default=None,
        help="Maximum dates to use for weather/training",
    )

    # Skip options
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip flight data download",
    )
    parser.add_argument(
        "--skip-weather",
        action="store_true",
        help="Skip weather data download",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training (just generate visualizations)",
    )

    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=15,
        help="Early stopping patience",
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
        "--viz-dir",
        type=str,
        default="plots/thermal_pred",
        help="Visualization output directory",
    )
    parser.add_argument(
        "--n-viz-samples",
        type=int,
        default=5,
        help="Number of samples for visualization",
    )

    args = parser.parse_args()

    # Print banner
    logger.info("=" * 60)
    logger.info("THERMAL PREDICTION - END-TO-END TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Airports: {args.airports}")
    logger.info(f"Database: {args.db}")
    logger.info(f"Weather dir: {args.weather_dir}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info("")

    start_time = datetime.now()

    try:
        # Step 1: Download flights
        if not args.skip_download:
            step_download_flights(args.airports, args.db, args.max_flights)
        else:
            logger.info("Skipping flight download (--skip-download)")

        # Step 2: Verify thermals
        stats = step_verify_thermals(args.db)

        # Step 3: Download weather
        if not args.skip_weather:
            step_download_weather(
                args.db,
                args.weather_dir,
                max_dates=args.max_dates,
            )
        else:
            logger.info("Skipping weather download (--skip-weather)")

        # Step 4: Train model
        if not args.skip_training:
            train_result = step_train_model(
                args.db,
                args.weather_dir,
                args.checkpoint_dir,
                args.tensorboard_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                early_stopping=args.early_stopping,
            )

            # Step 5: Generate visualizations
            step_generate_visualizations(
                args.db,
                args.weather_dir,
                args.checkpoint_dir,
                args.viz_dir,
                train_result["train_dates"],
                train_result["test_dates"],
                train_result["normalizer"],
                n_samples=args.n_viz_samples,
            )
        else:
            logger.info("Skipping training (--skip-training)")

        # Summary
        elapsed = datetime.now() - start_time
        logger.info("")
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE!")
        logger.info("=" * 60)
        logger.info(f"Total time: {elapsed}")
        logger.info(f"Checkpoints: {args.checkpoint_dir}")
        logger.info(f"Visualizations: {args.viz_dir}")
        logger.info(f"TensorBoard: {args.tensorboard_dir}")
        logger.info("")
        logger.info("Next steps:")
        logger.info("  1. View training curves:")
        logger.info(f"     uv run tensorboard --logdir {args.tensorboard_dir}")
        logger.info("  2. Generate predictions:")
        logger.info(f"     uv run python scripts/predict_thermals.py --date YYYY-MM-DD")
        logger.info("  3. View visualizations:")
        logger.info(f"     open {args.viz_dir}/")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
