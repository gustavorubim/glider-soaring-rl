"""
ERA5 configuration for thermal prediction.

Defines the weather variables, grid bounds, and other settings for
downloading and processing ERA5 reanalysis data.
"""

from dataclasses import dataclass
from typing import List


# Geographic bounds covering Central Florida thermal region
# Slightly larger than the actual flight data coverage (26.3°N-30.3°N, 83.0°W-81.0°W)
ERA5_BOUNDS = {
    "north": 30.5,
    "south": 26.0,
    "west": -83.5,
    "east": -80.5,
}

# ERA5 native resolution is 0.25 degrees
# This gives us a grid of approximately:
# Latitude: (30.5 - 26.0) / 0.25 = 18 points
# Longitude: (-80.5 - (-83.5)) / 0.25 = 12 points
GRID_RESOLUTION = 0.25  # degrees

# Hours to download (UTC) - typical Florida thermal hours
# Florida is UTC-5 (EST) or UTC-4 (EDT), so 12-21 UTC = 7am-5pm local
ERA5_HOURS = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

# Surface (single-level) variables
# These are key atmospheric variables related to thermal formation
SURFACE_VARIABLES = [
    "2m_temperature",                    # t2m - Surface instability indicator
    "boundary_layer_height",             # blh - Key for thermal tops
    "convective_available_potential_energy",  # cape - Convective potential
    "convective_inhibition",             # cin - Convective inhibition
    "surface_sensible_heat_flux",        # sshf - Primary thermal trigger
    "surface_solar_radiation_downwards", # ssrd - Ground heating
    "10m_u_component_of_wind",           # u10 - Wind drift (east component)
    "10m_v_component_of_wind",           # v10 - Wind drift (north component)
    "land_sea_mask",                     # lsm - Static terrain feature
]

# Pressure level variables (at 850, 700, 500 hPa)
# These capture the vertical atmospheric structure
PRESSURE_VARIABLES = [
    "temperature",           # t - Lapse rate, atmospheric stability
    "geopotential",          # z - Pressure height
    "specific_humidity",     # q - Moisture availability
    "vertical_velocity",     # w - Large-scale vertical motion
]

# Pressure levels (hPa)
PRESSURE_LEVELS = [850, 700, 500]

# Short names for ERA5 variables (used in NetCDF files)
VARIABLE_SHORT_NAMES = {
    "2m_temperature": "t2m",
    "boundary_layer_height": "blh",
    "convective_available_potential_energy": "cape",
    "convective_inhibition": "cin",
    "surface_sensible_heat_flux": "sshf",
    "surface_solar_radiation_downwards": "ssrd",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "land_sea_mask": "lsm",
    "temperature": "t",
    "geopotential": "z",
    "specific_humidity": "q",
    "vertical_velocity": "w",
}

# Total number of input channels for the model
# 9 surface variables + 4 pressure variables * 3 levels = 21 channels
N_SURFACE_CHANNELS = len(SURFACE_VARIABLES)
N_PRESSURE_CHANNELS = len(PRESSURE_VARIABLES) * len(PRESSURE_LEVELS)
N_INPUT_CHANNELS = N_SURFACE_CHANNELS + N_PRESSURE_CHANNELS


@dataclass
class GridConfig:
    """Configuration for the spatial grid."""
    lat_min: float = ERA5_BOUNDS["south"]
    lat_max: float = ERA5_BOUNDS["north"]
    lon_min: float = ERA5_BOUNDS["west"]
    lon_max: float = ERA5_BOUNDS["east"]
    resolution: float = GRID_RESOLUTION

    @property
    def n_lat(self) -> int:
        """Number of latitude grid points."""
        return int((self.lat_max - self.lat_min) / self.resolution) + 1

    @property
    def n_lon(self) -> int:
        """Number of longitude grid points."""
        return int((self.lon_max - self.lon_min) / self.resolution) + 1

    @property
    def shape(self) -> tuple:
        """Grid shape (n_lat, n_lon)."""
        return (self.n_lat, self.n_lon)


# Default grid configuration
DEFAULT_GRID = GridConfig()


def get_variable_description() -> str:
    """Return a formatted description of all ERA5 variables."""
    lines = ["ERA5 Variables for Thermal Prediction", "=" * 40, ""]

    lines.append("Surface Variables:")
    for i, var in enumerate(SURFACE_VARIABLES, 1):
        short = VARIABLE_SHORT_NAMES.get(var, "?")
        lines.append(f"  {i}. {var} ({short})")

    lines.append("")
    lines.append(f"Pressure Level Variables (at {PRESSURE_LEVELS} hPa):")
    for i, var in enumerate(PRESSURE_VARIABLES, 1):
        short = VARIABLE_SHORT_NAMES.get(var, "?")
        lines.append(f"  {i}. {var} ({short})")

    lines.append("")
    lines.append(f"Total input channels: {N_INPUT_CHANNELS}")

    return "\n".join(lines)
