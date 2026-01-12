#!/usr/bin/env python3
"""
Generate thermal predictions from weather data.

Uses a trained model to predict thermal probability heatmaps from ERA5 weather data.

Usage:
    uv run python scripts/predict_thermals.py --date 2024-03-15
    uv run python scripts/predict_thermals.py --date 2024-03-15 --hour 15
    uv run python scripts/predict_thermals.py --date 2024-03-15 --all-hours
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from thermal_prediction.inference.predictor import ThermalPredictor
from thermal_prediction.viz.heatmap_export import (
    export_prediction_heatmap,
    export_hourly_predictions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Generate thermal predictions from weather data"
    )

    # Input arguments
    parser.add_argument(
        "--date",
        type=str,
        required=True,
        help="Date to predict (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--hour",
        type=int,
        default=15,
        help="Hour (UTC) to predict (default: 15)",
    )
    parser.add_argument(
        "--all-hours",
        action="store_true",
        help="Generate predictions for all hours (12-21 UTC)",
    )
    parser.add_argument(
        "--weather-dir",
        type=str,
        default="weather_data/era5",
        help="Directory containing ERA5 files",
    )

    # Model arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/thermal_pred/best_model.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--normalizer",
        type=str,
        default="checkpoints/thermal_pred/normalizer.npz",
        help="Path to normalizer file",
    )

    # Output arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="predictions",
        help="Output directory for predictions",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Minimum probability threshold for export (default: 0.05)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (auto, cuda, cpu)",
    )

    args = parser.parse_args()

    # Check paths exist
    if not Path(args.checkpoint).exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        logger.error("Run 'uv run python scripts/train_thermal_pred.py' first.")
        sys.exit(1)

    weather_file = Path(args.weather_dir) / f"era5_{args.date}.nc"
    if not weather_file.exists():
        logger.error(f"Weather file not found: {weather_file}")
        logger.error(f"Run 'uv run python scripts/download_weather.py --dates {args.date}' first.")
        sys.exit(1)

    # Load predictor
    logger.info("Loading model...")
    normalizer_path = args.normalizer if Path(args.normalizer).exists() else None
    if normalizer_path is None:
        logger.warning(f"Normalizer not found: {args.normalizer}")
        logger.warning("Predictions may be inaccurate without normalization.")

    predictor = ThermalPredictor(
        checkpoint=args.checkpoint,
        normalizer_path=normalizer_path,
        device=args.device,
    )

    # Generate predictions
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.all_hours:
        # Generate for all hours
        logger.info(f"Generating predictions for {args.date}, all hours...")
        hours = list(range(12, 22))
        predictions = {}

        for hour in hours:
            try:
                heatmap = predictor.predict_date(args.date, args.weather_dir, hour)
                predictions[hour] = heatmap
                logger.info(f"  Hour {hour:02d}: max_prob={heatmap.max():.3f}")
            except Exception as e:
                logger.warning(f"  Hour {hour:02d}: Failed - {e}")

        # Export all predictions
        output_paths = export_hourly_predictions(
            predictions,
            str(output_dir),
            args.date,
            threshold=args.threshold,
        )
        logger.info(f"Saved {len(output_paths)} predictions to {output_dir}")

    else:
        # Generate for single hour
        logger.info(f"Generating prediction for {args.date} at hour {args.hour}...")
        heatmap = predictor.predict_date(args.date, args.weather_dir, args.hour)

        # Log statistics
        logger.info(f"Prediction statistics:")
        logger.info(f"  Min probability: {heatmap.min():.4f}")
        logger.info(f"  Max probability: {heatmap.max():.4f}")
        logger.info(f"  Mean probability: {heatmap.mean():.4f}")
        logger.info(f"  Cells above {args.threshold}: {(heatmap > args.threshold).sum()}")

        # Export
        output_path = output_dir / f"thermal_pred_{args.date}_{args.hour:02d}00.json"
        metadata = {
            "date": args.date,
            "hour": args.hour,
            "model": str(args.checkpoint),
            "type": "thermal_prediction",
        }
        export_prediction_heatmap(
            heatmap,
            str(output_path),
            threshold=args.threshold,
            metadata=metadata,
        )
        logger.info(f"Saved prediction to: {output_path}")

    # Print grid info for reference
    grid_info = predictor.get_grid_info()
    logger.info(f"Grid info: {grid_info['n_lat']}x{grid_info['n_lon']} cells")
    logger.info(
        f"Coverage: {grid_info['lat_min']}°N-{grid_info['lat_max']}°N, "
        f"{grid_info['lon_min']}°W-{grid_info['lon_max']}°W"
    )


if __name__ == "__main__":
    main()
