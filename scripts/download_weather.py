#!/usr/bin/env python3
"""
Download ERA5 weather data for dates with thermal observations.

Downloads ERA5 reanalysis data from Copernicus Climate Data Store (CDS)
for all dates that have thermal observations in the WeGlide database.

Prerequisites:
1. Register at https://cds.climate.copernicus.eu
2. Create ~/.cdsapirc with your API key:
   url: https://cds.climate.copernicus.eu/api
   key: <your-api-key>

Usage:
    uv run python scripts/download_weather.py
    uv run python scripts/download_weather.py --start-date 2020-01-01 --end-date 2024-01-01
    uv run python scripts/download_weather.py --dates 2024-03-15 2024-03-16
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from thermal_prediction.data.era5_client import ERA5Client
from thermal_prediction.data.thermal_loader import ThermalLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Download ERA5 weather data for dates with thermal observations"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="fl_weglide.sqlite",
        help="Path to thermal database (default: fl_weglide.sqlite)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="weather_data/era5",
        help="Output directory for ERA5 files (default: weather_data/era5)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date filter (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date filter (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--dates",
        type=str,
        nargs="+",
        default=None,
        help="Specific dates to download (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip dates with existing downloads (default: True)",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing",
        help="Re-download even if file exists",
    )
    parser.add_argument(
        "--max-dates",
        type=int,
        default=None,
        help="Maximum number of dates to download",
    )

    args = parser.parse_args()

    # Check database exists
    if not Path(args.db).exists():
        logger.error(f"Database not found: {args.db}")
        logger.error("Run 'uv run python data.py download' first to fetch flight data.")
        sys.exit(1)

    # Get dates from database or use provided dates
    if args.dates:
        dates = args.dates
        logger.info(f"Using {len(dates)} specified dates")
    else:
        logger.info("Querying database for dates with thermal observations...")
        thermal_loader = ThermalLoader(args.db)
        dates = thermal_loader.get_unique_dates()
        logger.info(f"Found {len(dates)} unique dates with thermals")

    # Apply date filters
    if args.start_date:
        dates = [d for d in dates if d >= args.start_date]
        logger.info(f"After start_date filter: {len(dates)} dates")

    if args.end_date:
        dates = [d for d in dates if d <= args.end_date]
        logger.info(f"After end_date filter: {len(dates)} dates")

    if args.max_dates:
        dates = dates[:args.max_dates]
        logger.info(f"Limited to {len(dates)} dates")

    if not dates:
        logger.error("No dates to download!")
        sys.exit(1)

    # Initialize ERA5 client
    client = ERA5Client(output_dir=args.output_dir)

    # Check which dates are already downloaded
    if args.skip_existing:
        existing = set(client.get_downloaded_dates())
        dates_to_download = [d for d in dates if d not in existing]
        n_existing = len(dates) - len(dates_to_download)
        if n_existing > 0:
            logger.info(f"Skipping {n_existing} dates with existing files")
        dates = dates_to_download

    if not dates:
        logger.info("All dates already downloaded!")
        return

    # Download
    logger.info(f"Downloading ERA5 data for {len(dates)} dates...")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("-" * 50)

    success_count = 0
    error_count = 0

    for i, date in enumerate(dates):
        logger.info(f"[{i + 1}/{len(dates)}] Downloading {date}...")
        try:
            output_path = client.download_day(date, skip_existing=args.skip_existing)
            logger.info(f"  Saved to: {output_path}")
            success_count += 1
        except Exception as e:
            logger.error(f"  Error: {e}")
            error_count += 1
            continue

    # Summary
    logger.info("-" * 50)
    logger.info(f"Download complete!")
    logger.info(f"  Success: {success_count}")
    logger.info(f"  Errors: {error_count}")
    logger.info(f"  Output: {args.output_dir}")


if __name__ == "__main__":
    main()
