"""
PyTorch dataset for thermal prediction.

Combines ERA5 weather data with thermal heatmaps for training.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .era5_config import (
    N_INPUT_CHANNELS,
    SURFACE_VARIABLES,
    PRESSURE_VARIABLES,
    PRESSURE_LEVELS,
    VARIABLE_SHORT_NAMES,
    ERA5_HOURS,
)
from .grid_alignment import GridAligner, ThermalInfo
from .thermal_loader import ThermalLoader


class WeatherNormalizer:
    """
    Z-score normalization for weather data.

    Computes mean and std per channel and applies normalization.
    """

    def __init__(self):
        self.mean = None
        self.std = None
        self.n_samples = 0
        self.fitted = False

    def fit(self, data: np.ndarray) -> None:
        """
        Fit normalizer to data.

        Args:
            data: Array of shape (N, C, H, W) or (C, H, W)
        """
        if data.ndim == 3:
            data = data[np.newaxis, ...]

        # Compute per-channel statistics
        self.mean = np.mean(data, axis=(0, 2, 3))
        self.std = np.std(data, axis=(0, 2, 3))

        # Prevent division by zero
        self.std[self.std < 1e-8] = 1.0

        self.n_samples = data.shape[0]
        self.fitted = True

    def partial_fit(self, data: np.ndarray) -> None:
        """
        Incrementally update statistics with new data.

        Args:
            data: Array of shape (N, C, H, W) or (C, H, W)
        """
        if data.ndim == 3:
            data = data[np.newaxis, ...]

        new_mean = np.mean(data, axis=(0, 2, 3))
        new_std = np.std(data, axis=(0, 2, 3))
        new_n = data.shape[0]

        if not self.fitted:
            self.mean = new_mean
            self.std = new_std
            self.n_samples = new_n
            self.fitted = True
        else:
            # Welford's online algorithm for mean and variance
            total_n = self.n_samples + new_n
            delta = new_mean - self.mean
            self.mean = self.mean + delta * (new_n / total_n)
            # Approximate combined std (not exact but reasonable)
            self.std = np.sqrt(
                (self.n_samples * self.std**2 + new_n * new_std**2) / total_n
            )
            self.n_samples = total_n

        # Prevent division by zero
        self.std[self.std < 1e-8] = 1.0

    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Apply z-score normalization.

        Args:
            data: Array of shape (C, H, W) or (N, C, H, W)

        Returns:
            Normalized array
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        if data.ndim == 3:
            return (data - self.mean[:, None, None]) / self.std[:, None, None]
        else:
            return (data - self.mean[None, :, None, None]) / self.std[None, :, None, None]

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Reverse normalization.

        Args:
            data: Normalized array

        Returns:
            Original-scale array
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform")

        if data.ndim == 3:
            return data * self.std[:, None, None] + self.mean[:, None, None]
        else:
            return data * self.std[None, :, None, None] + self.mean[None, :, None, None]

    def save(self, path: str) -> None:
        """Save normalizer parameters to file."""
        np.savez(
            path,
            mean=self.mean,
            std=self.std,
            n_samples=self.n_samples,
        )

    def load(self, path: str) -> None:
        """Load normalizer parameters from file."""
        data = np.load(path)
        self.mean = data["mean"]
        self.std = data["std"]
        self.n_samples = int(data["n_samples"])
        self.fitted = True


class ThermalPredictionDataset(Dataset):
    """
    PyTorch dataset for thermal prediction.

    Each sample contains:
        - X: Weather data tensor (C, H, W)
        - y: Thermal heatmap tensor (1, H, W)

    Usage:
        dataset = ThermalPredictionDataset(
            weather_dir="weather_data/era5",
            db_path="fl_weglide.sqlite",
            dates=["2024-03-15", "2024-03-16"],
        )
        X, y = dataset[0]
    """

    def __init__(
        self,
        weather_dir: str,
        db_path: str,
        dates: List[str],
        hours: Optional[List[int]] = None,
        normalizer: Optional[WeatherNormalizer] = None,
        heatmap_mode: str = "binary",
        transform: Optional[callable] = None,
    ):
        """
        Initialize dataset.

        Args:
            weather_dir: Directory containing ERA5 NetCDF files
            db_path: Path to SQLite database
            dates: List of dates (YYYY-MM-DD) to include
            hours: List of hours to use (default: ERA5_HOURS)
            normalizer: Optional pre-fitted normalizer
            heatmap_mode: Mode for creating heatmaps ("binary", "count", "strength")
            transform: Optional transform to apply to (X, y) pairs
        """
        self.weather_dir = Path(weather_dir)
        self.thermal_loader = ThermalLoader(db_path)
        self.grid_aligner = GridAligner()
        self.dates = dates
        self.hours = hours or ERA5_HOURS
        self.normalizer = normalizer
        self.heatmap_mode = heatmap_mode
        self.transform = transform

        # Build sample index: (date, hour) pairs
        self.samples = self._build_sample_index()

        # Cache for loaded weather data
        self._weather_cache = {}

    def _build_sample_index(self) -> List[Tuple[str, int]]:
        """Build index of (date, hour) pairs with available data."""
        samples = []

        for date in self.dates:
            # Check if weather file exists
            weather_file = self.weather_dir / f"era5_{date}.nc"
            if not weather_file.exists():
                continue

            # Add samples for each hour
            for hour in self.hours:
                samples.append((date, hour))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        date, hour = self.samples[idx]

        # Load weather data
        weather = self._load_weather(date, hour)

        # Load thermals and create heatmap
        thermals = self.thermal_loader.get_thermals_for_hour(date, hour)
        heatmap = self.grid_aligner.create_heatmap(thermals, mode=self.heatmap_mode)

        # Apply normalization
        if self.normalizer is not None:
            weather = self.normalizer.transform(weather)

        # Convert to tensors
        X = torch.from_numpy(weather).float()
        y = torch.from_numpy(heatmap[np.newaxis, ...]).float()

        # Apply transform
        if self.transform is not None:
            X, y = self.transform(X, y)

        return X, y

    def _load_weather(self, date: str, hour: int) -> np.ndarray:
        """
        Load weather data for a specific date and hour.

        Args:
            date: Date string (YYYY-MM-DD)
            hour: Hour (UTC)

        Returns:
            Weather array of shape (C, H, W)
        """
        cache_key = (date, hour)
        if cache_key in self._weather_cache:
            return self._weather_cache[cache_key]

        try:
            import xarray as xr
        except ImportError:
            raise ImportError("xarray not installed. Run: pip install xarray netCDF4")

        weather_file = self.weather_dir / f"era5_{date}.nc"
        ds = xr.open_dataset(weather_file)

        # Select time
        time_str = f"{date}T{hour:02d}:00"
        try:
            ds_hour = ds.sel(time=time_str, method="nearest")
        except KeyError:
            # Try alternative time selection
            ds_hour = ds.isel(time=self.hours.index(hour) if hour in self.hours else 0)

        # Stack all variables into channels
        channels = []

        # Surface variables
        for var_name in SURFACE_VARIABLES:
            short_name = VARIABLE_SHORT_NAMES.get(var_name, var_name)
            if short_name in ds_hour:
                data = ds_hour[short_name].values
                if data.ndim == 2:
                    channels.append(data)
                else:
                    # Handle unexpected dimensions
                    channels.append(data.squeeze())

        # Pressure level variables
        for var_name in PRESSURE_VARIABLES:
            short_name = VARIABLE_SHORT_NAMES.get(var_name, var_name)
            if short_name in ds_hour:
                data = ds_hour[short_name].values
                if "level" in ds_hour[short_name].dims:
                    # Multiple pressure levels
                    for level_idx in range(data.shape[0]):
                        channels.append(data[level_idx])
                else:
                    channels.append(data)

        ds.close()

        # Stack channels
        weather = np.stack(channels, axis=0).astype(np.float32)

        # Handle NaN values
        weather = np.nan_to_num(weather, nan=0.0, posinf=0.0, neginf=0.0)

        # Cache the result
        self._weather_cache[cache_key] = weather

        return weather

    def get_normalizer(self) -> WeatherNormalizer:
        """
        Get or compute normalizer from dataset.

        Returns:
            Fitted WeatherNormalizer
        """
        if self.normalizer is not None:
            return self.normalizer

        normalizer = WeatherNormalizer()

        # Compute statistics from all samples
        for date, hour in self.samples:
            weather = self._load_weather(date, hour)
            normalizer.partial_fit(weather[np.newaxis, ...])

        self.normalizer = normalizer
        return normalizer

    @property
    def n_channels(self) -> int:
        """Number of input channels."""
        return N_INPUT_CHANNELS

    @property
    def grid_shape(self) -> Tuple[int, int]:
        """Grid shape (H, W)."""
        return self.grid_aligner.get_grid_info()["shape"]


def create_splits(
    dates: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Create train/val/test splits by date.

    Args:
        dates: List of dates
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed

    Returns:
        (train_dates, val_dates, test_dates) tuple
    """
    rng = np.random.default_rng(seed)

    # Shuffle dates
    dates = dates.copy()
    rng.shuffle(dates)

    # Split
    n = len(dates)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_dates = dates[:n_train]
    val_dates = dates[n_train:n_train + n_val]
    test_dates = dates[n_train + n_val:]

    return train_dates, val_dates, test_dates


def save_splits(
    train_dates: List[str],
    val_dates: List[str],
    test_dates: List[str],
    path: str,
) -> None:
    """Save splits to JSON file."""
    with open(path, "w") as f:
        json.dump({
            "train": train_dates,
            "val": val_dates,
            "test": test_dates,
        }, f, indent=2)


def load_splits(path: str) -> Tuple[List[str], List[str], List[str]]:
    """Load splits from JSON file."""
    with open(path) as f:
        data = json.load(f)
    return data["train"], data["val"], data["test"]
