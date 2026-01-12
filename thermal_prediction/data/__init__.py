"""Data loading and preprocessing for thermal prediction."""

from .era5_config import (
    ERA5_BOUNDS,
    ERA5_HOURS,
    SURFACE_VARIABLES,
    PRESSURE_VARIABLES,
    DEFAULT_GRID,
    N_INPUT_CHANNELS,
)

__all__ = [
    "ERA5_BOUNDS",
    "ERA5_HOURS",
    "SURFACE_VARIABLES",
    "PRESSURE_VARIABLES",
    "DEFAULT_GRID",
    "N_INPUT_CHANNELS",
]

# Lazy imports to avoid circular dependencies
def __getattr__(name):
    if name == "ThermalLoader":
        from .thermal_loader import ThermalLoader
        return ThermalLoader
    elif name == "GridAligner":
        from .grid_alignment import GridAligner
        return GridAligner
    elif name == "ThermalPredictionDataset":
        from .dataset import ThermalPredictionDataset
        return ThermalPredictionDataset
    elif name == "WeatherNormalizer":
        from .dataset import WeatherNormalizer
        return WeatherNormalizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
