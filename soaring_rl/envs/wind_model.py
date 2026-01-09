"""
Wind model with shear and turbulence.

Provides realistic wind conditions for soaring simulation:
- Mean wind with altitude gradient (wind shear)
- Turbulence using simplified Dryden model
"""

from typing import Tuple, Optional
import math

import numpy as np


class WindModel:
    """
    Wind model with shear and turbulence.

    Features:
    - Wind speed increases with altitude (log profile)
    - Random turbulence with altitude-dependent intensity
    - Optional gust events
    """

    # Reference altitudes
    REFERENCE_ALT = 10.0  # meters (standard wind measurement height)
    SURFACE_ROUGHNESS = 0.1  # meters (terrain roughness)

    def __init__(
        self,
        mean_speed: float = 5.0,  # m/s at reference altitude
        mean_direction: float = 0.0,  # radians (0 = from north)
        turbulence_intensity: float = 0.1,  # Fraction of mean speed
        seed: Optional[int] = None,
    ):
        """
        Initialize wind model.

        Args:
            mean_speed: Mean wind speed at reference altitude (m/s)
            mean_direction: Wind direction (rad, 0 = from north, π/2 = from east)
            turbulence_intensity: Turbulence as fraction of mean speed
            seed: Random seed for reproducibility
        """
        self.mean_speed = mean_speed
        self.mean_direction = mean_direction
        self.turbulence_intensity = turbulence_intensity
        self.rng = np.random.default_rng(seed)

        # Turbulence state (for temporal correlation)
        self._turb_x = 0.0
        self._turb_y = 0.0
        self._turb_z = 0.0

    def get_wind_at_altitude(self, altitude: float) -> Tuple[float, float]:
        """
        Get mean wind components at altitude.

        Uses logarithmic wind profile (Prandtl).

        Args:
            altitude: Height above ground (meters)

        Returns:
            Tuple of (wind_x, wind_y) in m/s (x=east, y=north)
        """
        if altitude < 1.0:
            altitude = 1.0

        # Logarithmic wind profile
        # V(z) = V_ref * ln(z/z0) / ln(z_ref/z0)
        log_profile = math.log(altitude / self.SURFACE_ROUGHNESS)
        log_ref = math.log(self.REFERENCE_ALT / self.SURFACE_ROUGHNESS)

        if log_ref > 0:
            speed_factor = log_profile / log_ref
        else:
            speed_factor = 1.0

        # Clamp to reasonable range
        speed_factor = max(0.5, min(speed_factor, 3.0))

        speed = self.mean_speed * speed_factor

        # Convert to components (wind blows FROM direction)
        wind_x = -speed * math.sin(self.mean_direction)
        wind_y = -speed * math.cos(self.mean_direction)

        return wind_x, wind_y

    def get_turbulence(
        self,
        altitude: float,
        airspeed: float,
        dt: float,
    ) -> Tuple[float, float, float]:
        """
        Get turbulence velocity components.

        Uses simplified Dryden model with temporal correlation.

        Args:
            altitude: Height above ground (meters)
            airspeed: True airspeed (m/s)
            dt: Time step (seconds)

        Returns:
            Tuple of (turb_x, turb_y, turb_z) in m/s
        """
        if self.turbulence_intensity <= 0:
            return 0.0, 0.0, 0.0

        # Turbulence scale length (increases with altitude)
        L_u = min(altitude, 1000.0)
        L_v = L_u
        L_w = min(altitude, 500.0)

        # Turbulence intensity (decreases with altitude in CBL)
        sigma = self.mean_speed * self.turbulence_intensity
        if altitude > 100:
            # Reduced turbulence above boundary layer
            sigma *= math.exp(-(altitude - 100) / 1000)

        # Time constants
        if airspeed > 1.0:
            tau_u = L_u / airspeed
            tau_v = L_v / airspeed
            tau_w = L_w / airspeed
        else:
            tau_u = tau_v = tau_w = 10.0

        # First-order Markov process (Dryden approximation)
        alpha_u = math.exp(-dt / max(tau_u, 0.1))
        alpha_v = math.exp(-dt / max(tau_v, 0.1))
        alpha_w = math.exp(-dt / max(tau_w, 0.1))

        # Update turbulence state
        noise_u = self.rng.normal(0, sigma * math.sqrt(1 - alpha_u ** 2))
        noise_v = self.rng.normal(0, sigma * math.sqrt(1 - alpha_v ** 2))
        noise_w = self.rng.normal(0, sigma * 0.5 * math.sqrt(1 - alpha_w ** 2))

        self._turb_x = alpha_u * self._turb_x + noise_u
        self._turb_y = alpha_v * self._turb_y + noise_v
        self._turb_z = alpha_w * self._turb_z + noise_w

        return self._turb_x, self._turb_y, self._turb_z

    def get_wind(
        self,
        x: float,
        y: float,
        altitude: float,
        airspeed: float = 25.0,
        dt: float = 1.0,
        include_turbulence: bool = True,
    ) -> Tuple[float, float, float]:
        """
        Get total wind at position.

        Args:
            x: Position x (not used in simple model)
            y: Position y (not used in simple model)
            altitude: Height above ground (meters)
            airspeed: True airspeed for turbulence calculation
            dt: Time step for turbulence update
            include_turbulence: Whether to include turbulence

        Returns:
            Tuple of (wind_x, wind_y, wind_z) in m/s
        """
        # Mean wind
        wind_x, wind_y = self.get_wind_at_altitude(altitude)
        wind_z = 0.0

        # Add turbulence
        if include_turbulence:
            turb_x, turb_y, turb_z = self.get_turbulence(altitude, airspeed, dt)
            wind_x += turb_x
            wind_y += turb_y
            wind_z += turb_z

        return wind_x, wind_y, wind_z

    def get_headwind_component(
        self,
        altitude: float,
        heading: float,
    ) -> float:
        """
        Get headwind component for given flight heading.

        Args:
            altitude: Flight altitude (meters)
            heading: Aircraft heading (radians, 0 = north)

        Returns:
            Headwind component (positive = into wind)
        """
        wind_x, wind_y = self.get_wind_at_altitude(altitude)

        # Flight direction
        flight_x = math.sin(heading)
        flight_y = math.cos(heading)

        # Headwind is negative of dot product
        headwind = -(wind_x * flight_x + wind_y * flight_y)
        return headwind

    def reset(self, seed: Optional[int] = None):
        """Reset wind model state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._turb_x = 0.0
        self._turb_y = 0.0
        self._turb_z = 0.0

    def randomize(self):
        """Randomize wind parameters for domain randomization."""
        self.mean_speed = self.rng.uniform(0, 15)  # 0-15 m/s
        self.mean_direction = self.rng.uniform(0, 2 * math.pi)
        self.turbulence_intensity = self.rng.uniform(0.05, 0.2)

    def get_info(self) -> dict:
        """Get wind information for logging."""
        return {
            'mean_speed': self.mean_speed,
            'mean_direction_deg': math.degrees(self.mean_direction),
            'turbulence_intensity': self.turbulence_intensity,
        }
