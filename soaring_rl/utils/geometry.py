"""
Coordinate transformation utilities for soaring flight data.

Reused and extended from data.py for the RL pipeline.
"""

import math

import numpy as np


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate great-circle distance in meters between two points.

    Args:
        lat1, lon1: First point coordinates in degrees
        lat2, lon2: Second point coordinates in degrees

    Returns:
        Distance in meters
    """
    R = 6371000.0  # Earth radius in meters
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1, math.sqrt(a)))


def latlon_to_local_m(
    lat: np.ndarray,
    lon: np.ndarray,
    lat0: float,
    lon0: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert lat/lon to local meters using tangent plane approximation.

    Uses a simple ENU (East-North-Up) projection centered at (lat0, lon0).
    Accurate for distances up to ~100km from origin.

    Args:
        lat: Latitude array in degrees
        lon: Longitude array in degrees
        lat0: Origin latitude in degrees
        lon0: Origin longitude in degrees

    Returns:
        Tuple of (x, y) arrays in meters (East, North)
    """
    R = 6371000.0  # Earth radius in meters
    x = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * R
    return x, y


def local_m_to_latlon(
    x: float,
    y: float,
    lat0: float,
    lon0: float
) -> tuple[float, float]:
    """
    Convert local meters back to lat/lon.

    Args:
        x: East coordinate in meters
        y: North coordinate in meters
        lat0: Origin latitude in degrees
        lon0: Origin longitude in degrees

    Returns:
        Tuple of (lat, lon) in degrees
    """
    R = 6371000.0  # Earth radius in meters
    lat = lat0 + math.degrees(y / R)
    lon = lon0 + math.degrees(x / (R * math.cos(math.radians(lat0))))
    return lat, lon


def compute_bearing(
    lat1: float, lon1: float,
    lat2: float, lon2: float
) -> float:
    """
    Compute bearing from point 1 to point 2.

    Args:
        lat1, lon1: Start point in degrees
        lat2, lon2: End point in degrees

    Returns:
        Bearing in radians (0 = North, positive = clockwise)
    """
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)

    x = math.sin(dlon) * math.cos(lat2_r)
    y = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)

    return math.atan2(x, y)


def unwrap_angles(angles: np.ndarray) -> np.ndarray:
    """
    Unwrap angles to avoid discontinuity at 360°/0°.

    Args:
        angles: Array of angles in degrees

    Returns:
        Unwrapped angles in degrees
    """
    angles = np.asarray(angles, float)
    out = angles.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        if d > 180:
            out[i:] -= 360
        elif d < -180:
            out[i:] += 360
    return out


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-pi, pi] range.

    Args:
        angle: Angle in radians

    Returns:
        Normalized angle in radians
    """
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle
