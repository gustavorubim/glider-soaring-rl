"""
ERA5 client for downloading weather data from Copernicus Climate Data Store.

Requires:
1. Register at https://cds.climate.copernicus.eu
2. Create ~/.cdsapirc with your API key:
   url: https://cds.climate.copernicus.eu/api
   key: <your-api-key>
"""

import logging
from pathlib import Path
from typing import List, Optional

from .era5_config import (
    ERA5_BOUNDS,
    ERA5_HOURS,
    SURFACE_VARIABLES,
    PRESSURE_VARIABLES,
    PRESSURE_LEVELS,
)

logger = logging.getLogger(__name__)


class ERA5Client:
    """
    Download ERA5 reanalysis data from Copernicus Climate Data Store.

    Usage:
        client = ERA5Client(output_dir="weather_data/era5")
        client.download_day("2024-03-15")
    """

    def __init__(self, output_dir: str = "weather_data/era5"):
        """
        Initialize ERA5 client.

        Args:
            output_dir: Directory to store downloaded NetCDF files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    def _get_client(self):
        """Lazy initialization of CDS API client."""
        if self._client is None:
            try:
                import cdsapi
                self._client = cdsapi.Client()
            except ImportError:
                raise ImportError(
                    "cdsapi not installed. Run: pip install cdsapi\n"
                    "Also ensure you have ~/.cdsapirc configured."
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize CDS API client: {e}\n"
                    "Ensure ~/.cdsapirc is configured with your API key."
                )
        return self._client

    def download_day(
        self,
        date: str,
        bounds: Optional[dict] = None,
        hours: Optional[List[int]] = None,
        skip_existing: bool = True,
    ) -> Path:
        """
        Download ERA5 data for a single day.

        Args:
            date: Date in YYYY-MM-DD format
            bounds: Geographic bounds dict with north/south/east/west keys
            hours: List of hours (UTC) to download
            skip_existing: Skip if output file already exists

        Returns:
            Path to the downloaded NetCDF file
        """
        if bounds is None:
            bounds = ERA5_BOUNDS
        if hours is None:
            hours = ERA5_HOURS

        # Output file path
        output_path = self.output_dir / f"era5_{date}.nc"

        if skip_existing and output_path.exists():
            logger.info(f"Skipping {date} - already exists: {output_path}")
            return output_path

        # Parse date
        year, month, day = date.split("-")

        # Format hours for CDS API
        time_list = [f"{h:02d}:00" for h in hours]

        # Geographic area [North, West, South, East]
        area = [bounds["north"], bounds["west"], bounds["south"], bounds["east"]]

        logger.info(f"Downloading ERA5 for {date}...")

        # Download surface variables
        surface_file = self._download_surface(
            year, month, day, time_list, area, date
        )

        # Download pressure level variables
        pressure_file = self._download_pressure(
            year, month, day, time_list, area, date
        )

        # Merge files
        self._merge_files(surface_file, pressure_file, output_path)

        # Clean up temporary files
        if surface_file.exists():
            surface_file.unlink()
        if pressure_file.exists():
            pressure_file.unlink()

        logger.info(f"Saved to: {output_path}")
        return output_path

    def _download_surface(
        self,
        year: str,
        month: str,
        day: str,
        time_list: List[str],
        area: List[float],
        date: str,
    ) -> Path:
        """Download surface (single-level) variables."""
        output_file = self.output_dir / f"era5_surface_{date}.nc"

        request = {
            "product_type": "reanalysis",
            "format": "netcdf",
            "variable": SURFACE_VARIABLES,
            "year": year,
            "month": month,
            "day": day,
            "time": time_list,
            "area": area,
        }

        logger.debug(f"Surface request: {request}")
        client = self._get_client()
        client.retrieve(
            "reanalysis-era5-single-levels",
            request,
            str(output_file),
        )

        return output_file

    def _download_pressure(
        self,
        year: str,
        month: str,
        day: str,
        time_list: List[str],
        area: List[float],
        date: str,
    ) -> Path:
        """Download pressure level variables."""
        output_file = self.output_dir / f"era5_pressure_{date}.nc"

        request = {
            "product_type": "reanalysis",
            "format": "netcdf",
            "variable": PRESSURE_VARIABLES,
            "pressure_level": [str(p) for p in PRESSURE_LEVELS],
            "year": year,
            "month": month,
            "day": day,
            "time": time_list,
            "area": area,
        }

        logger.debug(f"Pressure request: {request}")
        client = self._get_client()
        client.retrieve(
            "reanalysis-era5-pressure-levels",
            request,
            str(output_file),
        )

        return output_file

    def _merge_files(
        self,
        surface_file: Path,
        pressure_file: Path,
        output_file: Path,
    ) -> None:
        """Merge surface and pressure level files into a single NetCDF."""
        try:
            import xarray as xr
        except ImportError:
            raise ImportError("xarray not installed. Run: pip install xarray netCDF4")

        logger.debug(f"Merging {surface_file} and {pressure_file}")

        # Load both datasets
        ds_surface = xr.open_dataset(surface_file)
        ds_pressure = xr.open_dataset(pressure_file)

        # Merge datasets
        ds_merged = xr.merge([ds_surface, ds_pressure])

        # Save merged dataset
        ds_merged.to_netcdf(output_file)

        # Close datasets
        ds_surface.close()
        ds_pressure.close()
        ds_merged.close()

    def download_date_range(
        self,
        dates: List[str],
        skip_existing: bool = True,
        progress_callback: Optional[callable] = None,
    ) -> List[Path]:
        """
        Download ERA5 data for multiple dates.

        Args:
            dates: List of dates in YYYY-MM-DD format
            skip_existing: Skip if output file already exists
            progress_callback: Optional callback(i, total, date) for progress

        Returns:
            List of paths to downloaded files
        """
        output_files = []
        total = len(dates)

        for i, date in enumerate(dates):
            if progress_callback:
                progress_callback(i, total, date)

            try:
                output_file = self.download_day(date, skip_existing=skip_existing)
                output_files.append(output_file)
            except Exception as e:
                logger.error(f"Failed to download {date}: {e}")
                continue

        return output_files

    def check_file_exists(self, date: str) -> bool:
        """Check if ERA5 data file exists for a date."""
        output_path = self.output_dir / f"era5_{date}.nc"
        return output_path.exists()

    def get_downloaded_dates(self) -> List[str]:
        """Get list of dates with existing ERA5 files."""
        dates = []
        for f in self.output_dir.glob("era5_*.nc"):
            # Extract date from filename era5_YYYY-MM-DD.nc
            name = f.stem  # era5_YYYY-MM-DD
            if name.startswith("era5_") and len(name) == 15:
                date = name[5:]  # YYYY-MM-DD
                dates.append(date)
        return sorted(dates)
