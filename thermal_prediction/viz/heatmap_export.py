"""
Heatmap export for Three.js visualization.

Converts prediction heatmaps to JSON format for the web viewer.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..data.era5_config import ERA5_BOUNDS, GRID_RESOLUTION


def export_prediction_heatmap(
    heatmap: np.ndarray,
    output_path: str,
    lat_min: float = ERA5_BOUNDS["south"],
    lat_max: float = ERA5_BOUNDS["north"],
    lon_min: float = ERA5_BOUNDS["west"],
    lon_max: float = ERA5_BOUNDS["east"],
    threshold: float = 0.05,
    metadata: Optional[Dict] = None,
) -> None:
    """
    Export prediction heatmap as JSON for Three.js visualization.

    Args:
        heatmap: Probability heatmap (H, W) with values in [0, 1]
        output_path: Path to output JSON file
        lat_min: Minimum latitude
        lat_max: Maximum latitude
        lon_min: Minimum longitude
        lon_max: Maximum longitude
        threshold: Minimum probability to include (filters low-prob cells)
        metadata: Optional metadata to include in output
    """
    h, w = heatmap.shape
    lat_step = (lat_max - lat_min) / h
    lon_step = (lon_max - lon_min) / w

    # Convert to cell-based format
    cells = []
    for i in range(h):
        for j in range(w):
            prob = float(heatmap[i, j])
            if prob > threshold:
                cells.append({
                    "lat": round(lat_min + (i + 0.5) * lat_step, 5),
                    "lon": round(lon_min + (j + 0.5) * lon_step, 5),
                    "probability": round(prob, 4),
                    "lat_idx": i,
                    "lon_idx": j,
                })

    data = {
        "grid": {
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "n_lat": h,
            "n_lon": w,
            "lat_step": lat_step,
            "lon_step": lon_step,
        },
        "cells": cells,
        "statistics": {
            "min_prob": float(heatmap.min()),
            "max_prob": float(heatmap.max()),
            "mean_prob": float(heatmap.mean()),
            "n_cells_above_threshold": len(cells),
            "total_cells": h * w,
        },
        "metadata": metadata or {},
    }

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)


def export_heatmap_grid(
    heatmap: np.ndarray,
    output_path: str,
    lat_min: float = ERA5_BOUNDS["south"],
    lat_max: float = ERA5_BOUNDS["north"],
    lon_min: float = ERA5_BOUNDS["west"],
    lon_max: float = ERA5_BOUNDS["east"],
    metadata: Optional[Dict] = None,
) -> None:
    """
    Export heatmap as a full grid (for WebGL texture or canvas rendering).

    Args:
        heatmap: Probability heatmap (H, W) with values in [0, 1]
        output_path: Path to output JSON file
        lat_min: Minimum latitude
        lat_max: Maximum latitude
        lon_min: Minimum longitude
        lon_max: Maximum longitude
        metadata: Optional metadata to include
    """
    h, w = heatmap.shape

    # Convert to list of lists (row-major order)
    grid_data = heatmap.tolist()

    data = {
        "type": "grid",
        "grid": {
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "n_lat": h,
            "n_lon": w,
        },
        "data": grid_data,
        "metadata": metadata or {},
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f)


def export_hourly_predictions(
    predictions: Dict[int, np.ndarray],
    output_dir: str,
    date: str,
    **kwargs,
) -> List[str]:
    """
    Export predictions for multiple hours.

    Args:
        predictions: Dictionary mapping hour -> heatmap
        output_dir: Output directory
        date: Date string for filenames
        **kwargs: Additional arguments for export_prediction_heatmap

    Returns:
        List of output file paths
    """
    output_paths = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for hour, heatmap in predictions.items():
        output_path = output_dir / f"thermal_pred_{date}_{hour:02d}00.json"
        metadata = {
            "date": date,
            "hour": hour,
            "type": "thermal_prediction",
        }
        export_prediction_heatmap(
            heatmap,
            str(output_path),
            metadata=metadata,
            **kwargs,
        )
        output_paths.append(str(output_path))

    return output_paths


def generate_colormap(n_colors: int = 256) -> List[List[int]]:
    """
    Generate a colormap for thermal predictions (yellow -> orange -> red).

    Args:
        n_colors: Number of colors in the map

    Returns:
        List of [R, G, B] colors
    """
    colors = []
    for i in range(n_colors):
        t = i / (n_colors - 1)

        if t < 0.5:
            # Yellow to orange
            r = 255
            g = int(255 - 128 * (t * 2))
            b = 0
        else:
            # Orange to red
            r = 255
            g = int(127 - 127 * ((t - 0.5) * 2))
            b = 0

        colors.append([r, g, b])

    return colors
