"""
Inference for thermal prediction.

Loads trained model and generates predictions from weather data.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from ..data.era5_config import ERA5_BOUNDS, N_INPUT_CHANNELS, DEFAULT_GRID
from ..data.dataset import WeatherNormalizer
from ..models.unet import ThermalUNet

logger = logging.getLogger(__name__)


class ThermalPredictor:
    """
    Generate thermal predictions from weather data.

    Loads a trained model and normalizer, then generates probability heatmaps.

    Usage:
        predictor = ThermalPredictor(
            checkpoint="checkpoints/thermal_pred/best_model.pt",
            normalizer_path="checkpoints/thermal_pred/normalizer.npz",
        )
        heatmap = predictor.predict_date("2024-03-15", weather_dir="weather_data/era5")
    """

    def __init__(
        self,
        checkpoint: str,
        normalizer_path: Optional[str] = None,
        device: str = "auto",
        model_class: type = ThermalUNet,
        model_kwargs: Optional[dict] = None,
    ):
        """
        Initialize predictor.

        Args:
            checkpoint: Path to model checkpoint
            normalizer_path: Path to normalizer file (optional)
            device: 'cuda', 'cpu', or 'auto'
            model_class: Model class to instantiate
            model_kwargs: Additional keyword arguments for model
        """
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Load model
        model_kwargs = model_kwargs or {}
        self.model = model_class(
            in_channels=N_INPUT_CHANNELS,
            out_channels=1,
            **model_kwargs,
        )

        # Load checkpoint
        checkpoint_data = torch.load(checkpoint, map_location=self.device)
        self.model.load_state_dict(checkpoint_data["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Loaded model from {checkpoint}")

        # Load normalizer
        self.normalizer = None
        if normalizer_path:
            self.normalizer = WeatherNormalizer()
            self.normalizer.load(normalizer_path)
            logger.info(f"Loaded normalizer from {normalizer_path}")

        # Grid configuration
        self.grid_config = DEFAULT_GRID

    @torch.no_grad()
    def predict(self, weather: np.ndarray) -> np.ndarray:
        """
        Generate prediction from weather data.

        Args:
            weather: Weather array of shape (C, H, W) or (1, C, H, W)

        Returns:
            Probability heatmap of shape (H, W)
        """
        # Add batch dimension if needed
        if weather.ndim == 3:
            weather = weather[np.newaxis, ...]

        # Apply normalization
        if self.normalizer is not None:
            weather = self.normalizer.transform(weather)

        # Convert to tensor
        X = torch.from_numpy(weather).float().to(self.device)

        # Predict
        pred = self.model(X)

        # Convert to numpy and remove batch/channel dimensions
        heatmap = pred.cpu().numpy()[0, 0]

        return heatmap

    def predict_date(
        self,
        date: str,
        weather_dir: str = "weather_data/era5",
        hour: int = 15,
    ) -> np.ndarray:
        """
        Generate prediction for a specific date.

        Args:
            date: Date in YYYY-MM-DD format
            weather_dir: Directory containing ERA5 files
            hour: Hour (UTC) to predict for

        Returns:
            Probability heatmap of shape (H, W)
        """
        weather = self._load_weather(date, weather_dir, hour)
        return self.predict(weather)

    def predict_all_hours(
        self,
        date: str,
        weather_dir: str = "weather_data/era5",
        hours: Optional[list] = None,
    ) -> dict:
        """
        Generate predictions for all hours of a date.

        Args:
            date: Date in YYYY-MM-DD format
            weather_dir: Directory containing ERA5 files
            hours: List of hours to predict (default: 12-21 UTC)

        Returns:
            Dictionary mapping hour -> heatmap
        """
        if hours is None:
            hours = list(range(12, 22))

        results = {}
        for hour in hours:
            try:
                heatmap = self.predict_date(date, weather_dir, hour)
                results[hour] = heatmap
            except Exception as e:
                logger.warning(f"Failed to predict for {date} hour {hour}: {e}")

        return results

    def _load_weather(
        self,
        date: str,
        weather_dir: str,
        hour: int,
    ) -> np.ndarray:
        """Load weather data for a specific date and hour."""
        try:
            import xarray as xr
        except ImportError:
            raise ImportError("xarray not installed. Run: pip install xarray netCDF4")

        from ..data.era5_config import (
            SURFACE_VARIABLES,
            PRESSURE_VARIABLES,
            VARIABLE_SHORT_NAMES,
        )

        weather_file = Path(weather_dir) / f"era5_{date}.nc"
        if not weather_file.exists():
            raise FileNotFoundError(f"Weather file not found: {weather_file}")

        ds = xr.open_dataset(weather_file)

        # Select time
        time_str = f"{date}T{hour:02d}:00"
        try:
            ds_hour = ds.sel(time=time_str, method="nearest")
        except KeyError:
            ds_hour = ds.isel(time=0)

        # Stack all variables
        channels = []

        for var_name in SURFACE_VARIABLES:
            short_name = VARIABLE_SHORT_NAMES.get(var_name, var_name)
            if short_name in ds_hour:
                data = ds_hour[short_name].values
                if data.ndim == 2:
                    channels.append(data)
                else:
                    channels.append(data.squeeze())

        for var_name in PRESSURE_VARIABLES:
            short_name = VARIABLE_SHORT_NAMES.get(var_name, var_name)
            if short_name in ds_hour:
                data = ds_hour[short_name].values
                if "level" in ds_hour[short_name].dims:
                    for level_idx in range(data.shape[0]):
                        channels.append(data[level_idx])
                else:
                    channels.append(data)

        ds.close()

        weather = np.stack(channels, axis=0).astype(np.float32)
        weather = np.nan_to_num(weather, nan=0.0, posinf=0.0, neginf=0.0)

        return weather

    def get_grid_info(self) -> dict:
        """Get grid information for the predictions."""
        return {
            "lat_min": self.grid_config.lat_min,
            "lat_max": self.grid_config.lat_max,
            "lon_min": self.grid_config.lon_min,
            "lon_max": self.grid_config.lon_max,
            "resolution": self.grid_config.resolution,
            "n_lat": self.grid_config.n_lat,
            "n_lon": self.grid_config.n_lon,
        }
