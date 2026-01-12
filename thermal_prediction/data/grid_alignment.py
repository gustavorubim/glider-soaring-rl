"""
Grid alignment for thermal prediction.

Maps thermal locations (lat/lon) to ERA5 grid cells and creates
target heatmaps for training.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .era5_config import DEFAULT_GRID, GridConfig


@dataclass
class ThermalInfo:
    """Information about a single thermal."""
    center_lat: float
    center_lon: float
    avg_climb: float
    radius_m: float
    net_gain: float
    start_t: int
    end_t: int
    flight_id: int


class GridAligner:
    """
    Align thermal locations to ERA5 grid cells.

    Creates target heatmaps for training the thermal prediction model.
    """

    def __init__(self, grid_config: Optional[GridConfig] = None):
        """
        Initialize grid aligner.

        Args:
            grid_config: Grid configuration (uses default if not provided)
        """
        self.config = grid_config or DEFAULT_GRID

        # Create lat/lon bin edges
        self.lat_bins = np.arange(
            self.config.lat_min,
            self.config.lat_max + self.config.resolution,
            self.config.resolution,
        )
        self.lon_bins = np.arange(
            self.config.lon_min,
            self.config.lon_max + self.config.resolution,
            self.config.resolution,
        )

        # Number of cells (bins - 1)
        self.n_lat = len(self.lat_bins) - 1
        self.n_lon = len(self.lon_bins) - 1

    def get_cell_indices(self, lat: float, lon: float) -> tuple:
        """
        Get grid cell indices for a lat/lon point.

        Args:
            lat: Latitude in degrees
            lon: Longitude in degrees

        Returns:
            (lat_idx, lon_idx) tuple, or (-1, -1) if outside grid
        """
        lat_idx = np.digitize(lat, self.lat_bins) - 1
        lon_idx = np.digitize(lon, self.lon_bins) - 1

        # Check bounds
        if lat_idx < 0 or lat_idx >= self.n_lat:
            return (-1, -1)
        if lon_idx < 0 or lon_idx >= self.n_lon:
            return (-1, -1)

        return (lat_idx, lon_idx)

    def get_cell_center(self, lat_idx: int, lon_idx: int) -> tuple:
        """
        Get the center lat/lon of a grid cell.

        Args:
            lat_idx: Latitude index
            lon_idx: Longitude index

        Returns:
            (lat, lon) tuple of cell center
        """
        lat = self.lat_bins[lat_idx] + self.config.resolution / 2
        lon = self.lon_bins[lon_idx] + self.config.resolution / 2
        return (lat, lon)

    def create_heatmap(
        self,
        thermals: List[ThermalInfo],
        mode: str = "binary",
        gaussian_sigma: float = 0.0,
    ) -> np.ndarray:
        """
        Create target heatmap from thermal locations.

        Args:
            thermals: List of ThermalInfo objects
            mode: Heatmap mode:
                - "binary": 1 if thermal present, 0 otherwise
                - "count": Number of thermals per cell
                - "strength": Sum of avg_climb values
                - "strength_max": Max avg_climb value
            gaussian_sigma: If > 0, apply Gaussian smoothing (in grid cells)

        Returns:
            np.ndarray of shape (n_lat, n_lon)
        """
        heatmap = np.zeros((self.n_lat, self.n_lon), dtype=np.float32)

        for thermal in thermals:
            lat_idx, lon_idx = self.get_cell_indices(
                thermal.center_lat, thermal.center_lon
            )

            if lat_idx < 0 or lon_idx < 0:
                continue  # Outside grid

            if mode == "binary":
                heatmap[lat_idx, lon_idx] = 1.0
            elif mode == "count":
                heatmap[lat_idx, lon_idx] += 1.0
            elif mode == "strength":
                heatmap[lat_idx, lon_idx] += thermal.avg_climb
            elif mode == "strength_max":
                heatmap[lat_idx, lon_idx] = max(
                    heatmap[lat_idx, lon_idx], thermal.avg_climb
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")

        # Normalize count and strength modes
        if mode == "count" and heatmap.max() > 0:
            heatmap /= heatmap.max()
        elif mode == "strength" and heatmap.max() > 0:
            heatmap /= heatmap.max()

        # Apply Gaussian smoothing if requested
        if gaussian_sigma > 0:
            from scipy.ndimage import gaussian_filter
            heatmap = gaussian_filter(heatmap, sigma=gaussian_sigma)

        return heatmap

    def create_radius_weighted_heatmap(
        self,
        thermals: List[ThermalInfo],
        resolution_m: float = 5000.0,
    ) -> np.ndarray:
        """
        Create heatmap with thermal radius influence.

        Each thermal contributes to multiple cells based on its radius.

        Args:
            thermals: List of ThermalInfo objects
            resolution_m: Approximate cell size in meters (for radius calculation)

        Returns:
            np.ndarray of shape (n_lat, n_lon)
        """
        heatmap = np.zeros((self.n_lat, self.n_lon), dtype=np.float32)

        for thermal in thermals:
            center_lat_idx, center_lon_idx = self.get_cell_indices(
                thermal.center_lat, thermal.center_lon
            )

            if center_lat_idx < 0 or center_lon_idx < 0:
                continue

            # Calculate influence radius in grid cells
            radius_cells = max(1, int(thermal.radius_m / resolution_m))

            # Add influence to nearby cells
            for di in range(-radius_cells, radius_cells + 1):
                for dj in range(-radius_cells, radius_cells + 1):
                    i = center_lat_idx + di
                    j = center_lon_idx + dj

                    if 0 <= i < self.n_lat and 0 <= j < self.n_lon:
                        # Distance-based weight (Gaussian-like decay)
                        dist = np.sqrt(di**2 + dj**2)
                        if dist <= radius_cells:
                            weight = np.exp(-0.5 * (dist / max(1, radius_cells / 2)) ** 2)
                            heatmap[i, j] = max(heatmap[i, j], weight * thermal.avg_climb)

        # Normalize
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        return heatmap

    def get_thermals_in_cell(
        self,
        thermals: List[ThermalInfo],
        lat_idx: int,
        lon_idx: int,
    ) -> List[ThermalInfo]:
        """
        Get all thermals that fall within a specific grid cell.

        Args:
            thermals: List of ThermalInfo objects
            lat_idx: Latitude index
            lon_idx: Longitude index

        Returns:
            List of ThermalInfo objects in the cell
        """
        result = []
        for thermal in thermals:
            t_lat_idx, t_lon_idx = self.get_cell_indices(
                thermal.center_lat, thermal.center_lon
            )
            if t_lat_idx == lat_idx and t_lon_idx == lon_idx:
                result.append(thermal)
        return result

    def get_grid_info(self) -> dict:
        """Get grid information as a dictionary."""
        return {
            "lat_min": self.config.lat_min,
            "lat_max": self.config.lat_max,
            "lon_min": self.config.lon_min,
            "lon_max": self.config.lon_max,
            "resolution": self.config.resolution,
            "n_lat": self.n_lat,
            "n_lon": self.n_lon,
            "shape": (self.n_lat, self.n_lon),
        }
