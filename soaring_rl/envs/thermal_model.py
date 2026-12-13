"""
Thermal model calibrated to WeGlide Florida flight data.

Based on analysis of ~1,500 detected thermals:
- Radius: 270-1250m (lognormal distribution)
- Strength: 0.2-2.4 m/s (lognormal distribution)

Uses Lenschow-Stephens vertical profile and Gaussian radial decay.
Performance optimized with Numba JIT compilation.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numba
import numpy as np


@numba.jit(nopython=True, cache=True, fastmath=True)
def _compute_total_lift_jit(
    x: float,
    y: float,
    alt: float,
    thermal_x: np.ndarray,
    thermal_y: np.ndarray,
    thermal_radius: np.ndarray,
    thermal_strength: np.ndarray,
    thermal_base_alt: np.ndarray,
    thermal_top_alt: np.ndarray,
    thermal_active: np.ndarray,
    period_x: float = 0.0, period_y: float = 0.0,
) -> float:
    """
    JIT-compiled thermal lift computation.

    Computes total lift from all thermals at given position.
    Uses vectorized distance calculation and Lenschow-Stephens profile.
    """
    total_lift = 0.0
    n_thermals = len(thermal_x)

    for i in range(n_thermals):
        if not thermal_active[i]:
            continue

        # Distance to thermal center
        dx = x - thermal_x[i]
        dy = y - thermal_y[i]
        if period_x > 0:
            dx -= period_x * np.rint(dx / period_x)
            dy -= period_y * np.rint(dy / period_y)
        r = np.sqrt(dx * dx + dy * dy)

        radius = thermal_radius[i]

        # Skip if too far (optimization)
        if r > radius * 2.0:
            continue

        # Radial profile - Gaussian decay with enhanced core
        if r < radius * 0.3:
            # Strong core (inner 30%)
            radial_factor = 1.0
        elif r < radius:
            # Gaussian decay outside core
            normalized_r = (r - radius * 0.3) / (radius * 0.7)
            radial_factor = np.exp(-2.0 * normalized_r * normalized_r)
        else:
            # Outside thermal - weak sink
            excess = (r - radius) / radius
            if excess < 1.0:
                radial_factor = -0.2 * (1.0 - excess)
            else:
                continue

        # Vertical profile - Lenschow-Stephens
        base_alt = thermal_base_alt[i]
        top_alt = thermal_top_alt[i]

        if alt < base_alt * 0.1:
            # Near surface - weak due to surface friction
            vertical_factor = 0.3 * (alt / (base_alt * 0.1)) if base_alt > 0 else 0.0
        elif alt > top_alt:
            # Above thermal - no lift
            vertical_factor = 0.0
        else:
            # Normalized height
            z_star = alt / top_alt if top_alt > 0 else 0.0
            if z_star < 0.4:
                vertical_factor = 0.6 + 1.0 * z_star
            else:
                vertical_factor = 1.0 * (1.0 - z_star) / 0.6

        total_lift += thermal_strength[i] * radial_factor * vertical_factor

    return total_lift


@dataclass
class Thermal:
    """Single thermal column."""
    x: float  # Center x position (meters)
    y: float  # Center y position (meters)
    radius: float  # Thermal radius (meters)
    strength: float  # Core climb rate (m/s)
    base_alt: float = 300.0  # Cloud base altitude (meters)
    top_alt: float = 2500.0  # Thermal top altitude (meters)
    active: bool = True

    def get_lift(
        self,
        x: float,
        y: float,
        alt: float,
    ) -> float:
        """
        Calculate thermal lift at a point.

        Args:
            x: Position x (meters)
            y: Position y (meters)
            alt: Altitude (meters)

        Returns:
            Vertical air velocity (m/s, positive up)
        """
        if not self.active:
            return 0.0

        # Horizontal distance from thermal center
        dx = x - self.x
        dy = y - self.y
        r = math.sqrt(dx * dx + dy * dy)

        # Radial profile - Gaussian decay with enhanced core
        if r < self.radius * 0.3:
            # Strong core (inner 30%)
            radial_factor = 1.0
        elif r < self.radius:
            # Gaussian decay outside core
            normalized_r = (r - self.radius * 0.3) / (self.radius * 0.7)
            radial_factor = math.exp(-2.0 * normalized_r ** 2)
        else:
            # Outside thermal - weak sink
            excess = (r - self.radius) / self.radius
            if excess < 1.0:
                radial_factor = -0.2 * (1.0 - excess)  # Compensating sink
            else:
                return 0.0

        # Vertical profile - Lenschow-Stephens
        vertical_factor = self._vertical_profile(alt)

        return self.strength * radial_factor * vertical_factor

    def _vertical_profile(self, alt: float) -> float:
        """
        Lenschow-Stephens vertical profile.

        Strength increases with altitude to ~1/3 of CBL height,
        then decreases toward cloud base.
        """
        if alt < self.base_alt * 0.1:
            # Near surface - weak due to surface friction
            return 0.3 * (alt / (self.base_alt * 0.1))

        if alt > self.top_alt:
            # Above thermal - no lift
            return 0.0

        # Normalized height (0 at surface, 1 at thermal top)
        z_star = alt / self.top_alt

        # Lenschow-Stephens profile
        # Peak at about z* = 0.3-0.4
        if z_star < 0.4:
            # Increasing with altitude
            return 0.6 + 1.0 * z_star
        else:
            # Decreasing toward top
            return 1.0 * (1.0 - z_star) / 0.6

    def distance_to_center(self, x: float, y: float) -> float:
        """Calculate horizontal distance to thermal center."""
        dx = x - self.x
        dy = y - self.y
        return math.sqrt(dx * dx + dy * dy)


class ThermalField:
    """
    Field of thermals calibrated to WeGlide Florida data.

    Generates realistic thermal distributions based on:
    - 348 analyzed flights
    - ~1,500 detected thermals
    - Florida summer conditions
    """

    # WeGlide Florida statistics
    RADIUS_MEAN = 450.0  # meters
    RADIUS_STD = 200.0
    RADIUS_MIN = 270.0
    RADIUS_MAX = 1250.0

    STRENGTH_MEAN = 1.2  # m/s
    STRENGTH_STD = 0.5
    STRENGTH_MIN = 0.2
    STRENGTH_MAX = 2.4

    # Thermal density (thermals per km²)
    DENSITY_EASY = 0.5
    DENSITY_MEDIUM = 0.3
    DENSITY_HARD = 0.15

    def __init__(
        self,
        bounds: Tuple[float, float, float, float],  # (x_min, y_min, x_max, y_max)
        density: float = 0.3,  # thermals per km²
        seed: Optional[int] = None,
        time_varying: bool = False,
        radius_mean: Optional[float] = None,
    ):
        """
        Initialize thermal field.

        Args:
            bounds: Field boundaries (x_min, y_min, x_max, y_max) in meters
            density: Thermal density (thermals per km²)
            seed: Random seed for reproducibility
            time_varying: Enable thermal lifecycle changes
            radius_mean: Median thermal radius in metres (default 450, the WeGlide circling
                radius). The clip range scales with it. ~150 suits the Allen (2006) updraft size.
        """
        self.bounds = bounds
        self.density = density
        self.time_varying = time_varying
        self.radius_mean = float(radius_mean or self.RADIUS_MEAN)
        k = self.radius_mean / self.RADIUS_MEAN
        self.radius_min, self.radius_max = self.RADIUS_MIN * k, self.RADIUS_MAX * k
        self.rng = np.random.default_rng(seed)

        self.thermals: List[Thermal] = []
        self._cached_statistics: Optional[dict] = None

        # Numpy arrays for JIT-compiled lift computation (Phase 2+3 optimization)
        self._thermal_x: Optional[np.ndarray] = None
        self._thermal_y: Optional[np.ndarray] = None
        self._thermal_radius: Optional[np.ndarray] = None
        self._thermal_strength: Optional[np.ndarray] = None
        self._thermal_base_alt: Optional[np.ndarray] = None
        self._thermal_top_alt: Optional[np.ndarray] = None
        self._thermal_active: Optional[np.ndarray] = None

        self._generate_thermals()

    def _generate_thermals(self):
        """Generate initial thermal field."""
        x_min, y_min, x_max, y_max = self.bounds
        area_km2 = (x_max - x_min) * (y_max - y_min) / 1e6

        n_thermals = int(area_km2 * self.density)
        # Only enforce minimum if density > 0 (allow empty field for testing)
        if self.density > 0:
            n_thermals = max(n_thermals, 1)

        self.thermals = []
        for _ in range(n_thermals):
            thermal = self._create_thermal()
            self.thermals.append(thermal)

        # Build numpy arrays for JIT-compiled lift computation
        self._build_thermal_arrays()

        # Invalidate statistics cache
        self._cached_statistics = None

    def _build_thermal_arrays(self):
        """Convert thermal list to numpy arrays for JIT computation."""
        n = len(self.thermals)
        if n == 0:
            self._thermal_x = np.empty(0, dtype=np.float64)
            self._thermal_y = np.empty(0, dtype=np.float64)
            self._thermal_radius = np.empty(0, dtype=np.float64)
            self._thermal_strength = np.empty(0, dtype=np.float64)
            self._thermal_base_alt = np.empty(0, dtype=np.float64)
            self._thermal_top_alt = np.empty(0, dtype=np.float64)
            self._thermal_active = np.empty(0, dtype=np.bool_)
            return

        self._thermal_x = np.array([t.x for t in self.thermals], dtype=np.float64)
        self._thermal_y = np.array([t.y for t in self.thermals], dtype=np.float64)
        self._thermal_radius = np.array([t.radius for t in self.thermals], dtype=np.float64)
        self._thermal_strength = np.array([t.strength for t in self.thermals], dtype=np.float64)
        self._thermal_base_alt = np.array([t.base_alt for t in self.thermals], dtype=np.float64)
        self._thermal_top_alt = np.array([t.top_alt for t in self.thermals], dtype=np.float64)
        self._thermal_active = np.array([t.active for t in self.thermals], dtype=np.bool_)

    def _create_thermal(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> Thermal:
        """Create a single thermal with realistic parameters."""
        x_min, y_min, x_max, y_max = self.bounds

        # Position
        if x is None:
            x = self.rng.uniform(x_min, x_max)
        if y is None:
            y = self.rng.uniform(y_min, y_max)

        # Radius - lognormal distribution clipped to observed range
        radius = self.rng.lognormal(
            mean=np.log(self.radius_mean),
            sigma=0.4
        )
        radius = np.clip(radius, self.radius_min, self.radius_max)

        # Strength - lognormal distribution clipped to observed range
        strength = self.rng.lognormal(
            mean=np.log(self.STRENGTH_MEAN),
            sigma=0.4
        )
        strength = np.clip(strength, self.STRENGTH_MIN, self.STRENGTH_MAX)

        # Altitude range - Florida summer convection
        base_alt = self.rng.uniform(200, 400)
        top_alt = self.rng.uniform(2000, 3000)

        return Thermal(
            x=x,
            y=y,
            radius=radius,
            strength=strength,
            base_alt=base_alt,
            top_alt=top_alt,
            active=True,
        )

    def get_lift(self, x: float, y: float, alt: float) -> float:
        """
        Calculate total thermal lift at a point.

        Uses JIT-compiled function for performance.
        """
        if self._thermal_x is None or len(self._thermal_x) == 0:
            return 0.0

        return _compute_total_lift_jit(
            x, y, alt,
            self._thermal_x,
            self._thermal_y,
            self._thermal_radius,
            self._thermal_strength,
            self._thermal_base_alt,
            self._thermal_top_alt,
            self._thermal_active,
        )

    def get_nearest_thermal(
        self,
        x: float,
        y: float,
    ) -> Tuple[Optional[Thermal], float]:
        """
        Find nearest thermal to position.

        Returns:
            Tuple of (thermal, distance) or (None, inf)
        """
        nearest = None
        min_dist = float('inf')

        for thermal in self.thermals:
            if not thermal.active:
                continue

            dist = thermal.distance_to_center(x, y)
            if dist < min_dist:
                min_dist = dist
                nearest = thermal

        return nearest, min_dist

    def get_thermals_in_radius(
        self,
        x: float,
        y: float,
        radius: float,
    ) -> List[Thermal]:
        """Get all thermals within radius of position."""
        result = []
        for thermal in self.thermals:
            if not thermal.active:
                continue
            if thermal.distance_to_center(x, y) <= radius:
                result.append(thermal)
        return result

    def update(self, dt: float):
        """
        Update thermal field (for time-varying thermals).

        Args:
            dt: Time step (seconds)
        """
        if not self.time_varying:
            return

        # Simple lifecycle: random activation/deactivation
        changed = False
        for thermal in self.thermals:
            if self.rng.random() < 0.001 * dt:
                thermal.active = not thermal.active
                changed = True

        # Occasionally spawn new thermals
        if self.rng.random() < 0.0005 * dt:
            new_thermal = self._create_thermal()
            self.thermals.append(new_thermal)
            changed = True

        # Remove old inactive thermals
        old_count = len(self.thermals)
        self.thermals = [t for t in self.thermals if t.active or self.rng.random() > 0.1]
        if len(self.thermals) != old_count:
            changed = True

        # Rebuild JIT arrays if thermal field changed (activation, spawn, or removal)
        if changed:
            self._build_thermal_arrays()
            self._cached_statistics = None  # Invalidate stats cache

    def reset(self, seed: Optional[int] = None):
        """Reset thermal field with new random configuration."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._generate_thermals()

    def get_statistics(self) -> dict:
        """Get thermal field statistics (cached for performance)."""
        if self._cached_statistics is not None:
            return self._cached_statistics

        active = [t for t in self.thermals if t.active]
        if not active:
            self._cached_statistics = {'n_thermals': 0}
            return self._cached_statistics

        radii = [t.radius for t in active]
        strengths = [t.strength for t in active]

        self._cached_statistics = {
            'n_thermals': len(active),
            'radius_mean': float(np.mean(radii)),
            'radius_std': float(np.std(radii)),
            'strength_mean': float(np.mean(strengths)),
            'strength_std': float(np.std(strengths)),
        }
        return self._cached_statistics

    def to_array(self) -> np.ndarray:
        """
        Convert thermal field to array for observation.

        Returns:
            Array of shape (n_thermals, 5) with [x, y, radius, strength, active]
        """
        if not self.thermals:
            return np.zeros((0, 5), dtype=np.float32)

        data = []
        for t in self.thermals:
            data.append([t.x, t.y, t.radius, t.strength, float(t.active)])
        return np.array(data, dtype=np.float32)
