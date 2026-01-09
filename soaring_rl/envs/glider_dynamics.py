"""
ASK-21 glider dynamics model.

3-DoF point-mass model with coordinated turns.
Provides realistic sailplane flight mechanics for RL training.
"""

from dataclasses import dataclass
from typing import Tuple
import math

import numpy as np


@dataclass
class GliderState:
    """Complete glider state."""
    # Position (meters, local frame)
    x: float = 0.0
    y: float = 0.0
    alt: float = 1000.0  # Altitude above ground

    # Velocity (m/s)
    vx: float = 0.0
    vy: float = 25.0  # Initial heading north at 25 m/s
    vz: float = 0.0

    # Attitude (radians)
    bank: float = 0.0  # Roll angle (positive = right wing down)
    pitch: float = 0.0  # Pitch angle (positive = nose up)
    heading: float = 0.0  # Yaw angle (0 = north, positive = east)

    # Rates (rad/s)
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0

    def copy(self) -> 'GliderState':
        """Create a copy of this state."""
        return GliderState(
            x=self.x, y=self.y, alt=self.alt,
            vx=self.vx, vy=self.vy, vz=self.vz,
            bank=self.bank, pitch=self.pitch, heading=self.heading,
            roll_rate=self.roll_rate, pitch_rate=self.pitch_rate, yaw_rate=self.yaw_rate,
        )

    @property
    def position(self) -> np.ndarray:
        """Position as [x, y, alt] array."""
        return np.array([self.x, self.y, self.alt])

    @property
    def velocity(self) -> np.ndarray:
        """Velocity as [vx, vy, vz] array."""
        return np.array([self.vx, self.vy, self.vz])

    @property
    def groundspeed(self) -> float:
        """Horizontal speed (m/s)."""
        return math.sqrt(self.vx ** 2 + self.vy ** 2)

    @property
    def airspeed(self) -> float:
        """Total airspeed (m/s)."""
        return math.sqrt(self.vx ** 2 + self.vy ** 2 + self.vz ** 2)

    def to_array(self) -> np.ndarray:
        """Convert to observation array [12D]."""
        return np.array([
            self.x, self.y, self.alt,
            self.vx, self.vy, self.vz,
            self.bank, self.pitch,
            self.roll_rate, self.pitch_rate,
            self.heading, self.groundspeed,
        ], dtype=np.float32)


class GliderDynamics:
    """
    ASK-21 sailplane dynamics model.

    Uses a 3-DoF point-mass model with:
    - Realistic polar curve (L/D = 34 at best glide)
    - Coordinated turn dynamics
    - Control rate limits for realism

    Reference: ASK-21 flight manual and polar data.
    """

    # ASK-21 parameters
    MASS = 500.0  # kg (with pilot)
    WING_AREA = 17.95  # m²
    WING_SPAN = 17.0  # m
    ASPECT_RATIO = 17.0
    BEST_LD = 34.0  # Best glide ratio at ~85 km/h
    MIN_SINK = 0.65  # m/s at best L/D speed

    # Aerodynamic coefficients
    CD0 = 0.0108  # Parasitic drag
    K = 0.0185  # Induced drag factor (1 / (pi * AR * e))
    CL_MAX = 1.5  # Maximum lift coefficient

    # Speed limits (m/s)
    V_STALL = 18.0  # ~65 km/h stall speed
    V_NE = 55.0  # ~200 km/h never exceed
    V_BEST_LD = 24.0  # ~85 km/h best glide

    # Control limits (radians)
    MAX_BANK = math.radians(60)  # ±60° bank
    MAX_PITCH = math.radians(15)  # ±15° pitch
    MAX_BANK_RATE = math.radians(30)  # 30°/s roll rate limit
    MAX_PITCH_RATE = math.radians(10)  # 10°/s pitch rate limit

    # Physics
    G = 9.81  # Gravity (m/s²)
    RHO = 1.225  # Air density at sea level (kg/m³)

    def __init__(
        self,
        dt: float = 1.0,
        altitude_density_correction: bool = True,
    ):
        """
        Initialize dynamics model.

        Args:
            dt: Simulation timestep (seconds)
            altitude_density_correction: Adjust air density with altitude
        """
        self.dt = dt
        self.altitude_density_correction = altitude_density_correction

    def get_air_density(self, altitude: float) -> float:
        """
        Get air density at altitude.

        Uses exponential atmosphere model.
        """
        if not self.altitude_density_correction:
            return self.RHO

        # Scale height ~8500m
        return self.RHO * math.exp(-altitude / 8500.0)

    def get_lift_coefficient(self, airspeed: float, load_factor: float = 1.0) -> float:
        """
        Calculate lift coefficient for level flight.

        Args:
            airspeed: True airspeed (m/s)
            load_factor: Load factor (1.0 for level, higher in turns)

        Returns:
            Required CL for flight
        """
        if airspeed < 1.0:
            return self.CL_MAX

        rho = self.RHO  # Simplified
        q = 0.5 * rho * airspeed ** 2  # Dynamic pressure
        lift_required = self.MASS * self.G * load_factor

        cl = lift_required / (q * self.WING_AREA)
        return min(cl, self.CL_MAX)

    def get_drag_coefficient(self, cl: float) -> float:
        """
        Calculate drag coefficient from polar.

        Uses quadratic polar: CD = CD0 + K * CL²
        """
        return self.CD0 + self.K * cl ** 2

    def get_sink_rate(
        self,
        airspeed: float,
        bank_angle: float = 0.0,
        altitude: float = 1000.0,
    ) -> float:
        """
        Calculate sink rate at given airspeed and bank.

        Args:
            airspeed: True airspeed (m/s)
            bank_angle: Bank angle (radians)
            altitude: Altitude for density correction

        Returns:
            Sink rate (m/s, positive down)
        """
        if airspeed < self.V_STALL:
            # Stalled - high sink rate
            return 5.0 + (self.V_STALL - airspeed) * 2.0

        # Load factor in coordinated turn
        cos_bank = math.cos(bank_angle)
        if cos_bank < 0.1:
            cos_bank = 0.1  # Prevent division by zero
        load_factor = 1.0 / cos_bank

        # Calculate coefficients
        rho = self.get_air_density(altitude)
        cl = self.get_lift_coefficient(airspeed, load_factor)
        cd = self.get_drag_coefficient(cl)

        # L/D ratio
        if cl > 0:
            ld = cl / cd
        else:
            ld = 1.0

        # Sink rate = V / (L/D) * load_factor
        # Additional sink from induced drag in turn
        sink = airspeed / ld * load_factor

        # Minimum sink rate floor
        return max(sink, 0.1)

    def get_turn_rate(self, airspeed: float, bank_angle: float) -> float:
        """
        Calculate turn rate for coordinated turn.

        Args:
            airspeed: True airspeed (m/s)
            bank_angle: Bank angle (radians)

        Returns:
            Turn rate (rad/s)
        """
        if airspeed < 1.0:
            return 0.0

        # omega = g * tan(bank) / V
        return self.G * math.tan(bank_angle) / airspeed

    def step(
        self,
        state: GliderState,
        bank_cmd: float,
        pitch_cmd: float,
        wind_x: float = 0.0,
        wind_y: float = 0.0,
        thermal_lift: float = 0.0,
    ) -> GliderState:
        """
        Advance simulation by one timestep.

        Args:
            state: Current glider state
            bank_cmd: Commanded bank angle [-1, 1] -> [-60°, +60°]
            pitch_cmd: Commanded pitch [-1, 1] -> controls speed
            wind_x: Wind velocity east component (m/s)
            wind_y: Wind velocity north component (m/s)
            thermal_lift: Vertical air motion (m/s, positive up)

        Returns:
            New state after dt seconds
        """
        # Scale commands to physical limits
        target_bank = bank_cmd * self.MAX_BANK
        # Pitch command maps to speed change (simplified)
        # Negative pitch (nose down) = accelerate, positive = slow down

        # Apply rate limits to bank
        bank_error = target_bank - state.bank
        max_bank_change = self.MAX_BANK_RATE * self.dt
        bank_change = np.clip(bank_error, -max_bank_change, max_bank_change)
        new_bank = state.bank + bank_change

        # Clamp bank angle
        new_bank = np.clip(new_bank, -self.MAX_BANK, self.MAX_BANK)

        # Calculate airspeed (ground speed minus wind)
        airspeed_x = state.vx - wind_x
        airspeed_y = state.vy - wind_y
        airspeed = math.sqrt(airspeed_x ** 2 + airspeed_y ** 2 + state.vz ** 2)

        # Speed control via pitch
        target_speed = self.V_BEST_LD + pitch_cmd * 10.0  # ±10 m/s from best glide
        target_speed = np.clip(target_speed, self.V_STALL + 2.0, self.V_NE - 10.0)

        # Smooth speed change
        speed_error = target_speed - airspeed
        speed_change = np.clip(speed_error * 0.5, -2.0, 2.0) * self.dt

        # Calculate new heading from turn rate
        turn_rate = self.get_turn_rate(airspeed, new_bank)
        new_heading = state.heading + turn_rate * self.dt

        # Normalize heading to [0, 2π]
        while new_heading >= 2 * math.pi:
            new_heading -= 2 * math.pi
        while new_heading < 0:
            new_heading += 2 * math.pi

        # Calculate sink rate (negative of climb)
        sink = self.get_sink_rate(airspeed, new_bank, state.alt)

        # Net vertical velocity = thermal lift - sink rate
        new_vz = thermal_lift - sink

        # Update airspeed magnitude
        new_airspeed = airspeed + speed_change

        # Calculate new horizontal velocity components (airspeed frame)
        new_vx = new_airspeed * math.sin(new_heading) + wind_x
        new_vy = new_airspeed * math.cos(new_heading) + wind_y

        # Update position
        new_x = state.x + (state.vx + new_vx) / 2 * self.dt
        new_y = state.y + (state.vy + new_vy) / 2 * self.dt
        new_alt = state.alt + (state.vz + new_vz) / 2 * self.dt

        # Prevent negative altitude
        new_alt = max(new_alt, 0.0)

        # Calculate rates for observation
        new_roll_rate = (new_bank - state.bank) / self.dt
        new_yaw_rate = turn_rate
        new_pitch_rate = 0.0  # Simplified - could derive from vz change

        return GliderState(
            x=new_x,
            y=new_y,
            alt=new_alt,
            vx=new_vx,
            vy=new_vy,
            vz=new_vz,
            bank=new_bank,
            pitch=state.pitch,  # Simplified
            heading=new_heading,
            roll_rate=new_roll_rate,
            pitch_rate=new_pitch_rate,
            yaw_rate=new_yaw_rate,
        )

    def get_polar_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get speed polar data for visualization.

        Returns:
            Tuple of (airspeeds, sink_rates) arrays
        """
        speeds = np.linspace(self.V_STALL, self.V_NE, 50)
        sinks = np.array([self.get_sink_rate(v) for v in speeds])
        return speeds, sinks

    def get_best_glide_speed(self, headwind: float = 0.0) -> float:
        """
        Calculate best glide speed accounting for wind.

        McCready theory: increase speed into headwind.
        """
        # Simple approximation - proper solution requires polar analysis
        adjustment = headwind * 0.5  # Add half the headwind to best speed
        return np.clip(
            self.V_BEST_LD + adjustment,
            self.V_STALL + 5.0,
            self.V_NE - 10.0
        )
