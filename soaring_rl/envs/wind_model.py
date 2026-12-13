"""
Wind model with shear and turbulence.

Provides realistic wind conditions for soaring simulation:
- Mean wind with altitude gradient (wind shear)
- Turbulence using simplified Dryden model

Performance optimized with Numba JIT compilation.
"""

import math
from typing import Optional, Tuple

import numba
import numpy as np


@numba.jit(nopython=True, cache=True, fastmath=True)
def _get_turbulence_jit(
    altitude: float,
    airspeed: float,
    dt: float,
    mean_speed: float,
    turbulence_intensity: float,
    turb_x: float,
    turb_y: float,
    turb_z: float,
    noise_u: float,
    noise_v: float,
    noise_w: float,
) -> tuple:
    """
    JIT-compiled Dryden turbulence model.

    Random noise must be passed in from Python to respect per-env seed.

    Returns tuple of (turb_x, turb_y, turb_z).
    """
    if turbulence_intensity <= 0:
        return 0.0, 0.0, 0.0

    # Turbulence scale length
    L_u = min(altitude, 1000.0)
    L_v = L_u
    L_w = min(altitude, 500.0)

    # Turbulence intensity
    sigma = mean_speed * turbulence_intensity
    if altitude > 100:
        sigma *= np.exp(-(altitude - 100) / 1000)

    # Time constants
    if airspeed > 1.0:
        tau_u = L_u / airspeed
        tau_v = L_v / airspeed
        tau_w = L_w / airspeed
    else:
        tau_u = 10.0
        tau_v = 10.0
        tau_w = 10.0

    # First-order Markov process
    if tau_u < 0.1:
        tau_u = 0.1
    if tau_v < 0.1:
        tau_v = 0.1
    if tau_w < 0.1:
        tau_w = 0.1

    alpha_u = np.exp(-dt / tau_u)
    alpha_v = np.exp(-dt / tau_v)
    alpha_w = np.exp(-dt / tau_w)

    # Noise scaling
    sqrt_factor_u = np.sqrt(1 - alpha_u * alpha_u)
    sqrt_factor_v = np.sqrt(1 - alpha_v * alpha_v)
    sqrt_factor_w = np.sqrt(1 - alpha_w * alpha_w)

    # Scale pre-generated noise (passed in from seeded RNG)
    scaled_noise_u = noise_u * sigma * sqrt_factor_u
    scaled_noise_v = noise_v * sigma * sqrt_factor_v
    scaled_noise_w = noise_w * sigma * 0.5 * sqrt_factor_w

    # Update turbulence state
    new_turb_x = alpha_u * turb_x + scaled_noise_u
    new_turb_y = alpha_v * turb_y + scaled_noise_v
    new_turb_z = alpha_w * turb_z + scaled_noise_w

    return new_turb_x, new_turb_y, new_turb_z


@numba.jit(nopython=True, cache=True, fastmath=True)
def _get_wind_at_altitude_jit(
    altitude: float,
    mean_speed: float,
    mean_direction: float,
    log_ref: float,
    surface_roughness: float,
) -> tuple:
    """
    JIT-compiled wind profile calculation.

    Returns tuple of (wind_x, wind_y).
    """
    if altitude < 1.0:
        altitude = 1.0

    # Logarithmic wind profile
    log_profile = np.log(altitude / surface_roughness)
    speed_factor = log_profile / log_ref

    # Clamp to reasonable range
    if speed_factor < 0.5:
        speed_factor = 0.5
    elif speed_factor > 3.0:
        speed_factor = 3.0

    speed = mean_speed * speed_factor

    # Convert to components (wind blows FROM direction)
    wind_x = -speed * np.sin(mean_direction)
    wind_y = -speed * np.cos(mean_direction)

    return wind_x, wind_y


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

    # Pre-computed log constant for wind profile (performance optimization)
    _LOG_REF = math.log(REFERENCE_ALT / SURFACE_ROUGHNESS)  # log(10/0.1) = log(100)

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
        self.measured_wind = None
        self.sounding_day = None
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
        JIT-compiled for performance.

        Args:
            altitude: Height above ground (meters)

        Returns:
            Tuple of (wind_x, wind_y) in m/s (x=east, y=north)
        """
        if self.measured_wind is not None:
            heights,east,north=self.measured_wind
            return float(np.interp(altitude,heights,east)),float(np.interp(altitude,heights,north))
        return _get_wind_at_altitude_jit(
            altitude,
            self.mean_speed,
            self.mean_direction,
            self._LOG_REF,
            self.SURFACE_ROUGHNESS,
        )

    def get_turbulence(
        self,
        altitude: float,
        airspeed: float,
        dt: float,
    ) -> Tuple[float, float, float]:
        """
        Get turbulence velocity components.

        Uses simplified Dryden model with temporal correlation.
        JIT-compiled for performance.

        Args:
            altitude: Height above ground (meters)
            airspeed: True airspeed (m/s)
            dt: Time step (seconds)

        Returns:
            Tuple of (turb_x, turb_y, turb_z) in m/s
        """
        # Generate noise using seeded RNG (not global state)
        noise_u = self.rng.standard_normal()
        noise_v = self.rng.standard_normal()
        noise_w = self.rng.standard_normal()

        self._turb_x, self._turb_y, self._turb_z = _get_turbulence_jit(
            altitude,
            airspeed,
            dt,
            self.mean_speed,
            self.turbulence_intensity,
            self._turb_x,
            self._turb_y,
            self._turb_z,
            noise_u,
            noise_v,
            noise_w,
        )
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
