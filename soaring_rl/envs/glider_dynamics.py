"""
ASK-21 glider dynamics model.

3-DoF point-mass model with coordinated turns.
Provides realistic sailplane flight mechanics for RL training.
Performance optimized with Numba JIT compilation.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import numba
import numpy as np


# Compile the aerodynamic lift limit independently of the fast-math flight step.
# A lazily cached specialization can otherwise depend on its first caller and
# change a deterministic policy's closed-loop trajectory on identical seeds.
@numba.njit(
    "float64(float64, float64, float64, float64, float64, float64, float64)",
    fastmath=False,
    cache=False,
)
def _supported_bank(bank, airspeed, mass, area, rho, gravity, cl_max):
    """Bank attainable in a coordinated steady glide at this horizontal airspeed."""
    max_load = 0.5 * rho * airspeed**2 * area * cl_max / (mass * gravity)
    limit = math.acos(1.0 / max_load) if max_load > 1.0 else 0.0
    return min(max(bank, -limit), limit)


# JIT-compiled core dynamics computation
# The flight step calls another compiled helper. Recompile this small kernel per
# process to avoid consuming stale native code after a simulator revision changes.
@numba.jit(nopython=True, cache=False, fastmath=True)
def _step_dynamics_jit(
    # Current state
    x: float, y: float, alt: float,
    vx: float, vy: float, vz: float,
    bank: float, heading: float,
    # Commands
    bank_cmd: float, pitch_cmd: float,
    # External forces
    wind_x: float, wind_y: float, wind_z: float, thermal_lift: float,
    # Parameters
    dt: float,
    max_bank: float, max_bank_rate: float,
    v_stall: float, v_ne: float, v_best_ld: float,
    cd0: float, k: float, cl_max: float,
    mass: float, wing_area: float, rho: float, g: float,
    energy_exchange: bool = False,
    command_acceleration: float = 0.0,
) -> tuple:
    """
    JIT-compiled glider dynamics step.

    Returns tuple of new state values.
    """
    # Scale commands to physical limits
    target_bank = bank_cmd * max_bank

    # Apply rate limits to bank
    bank_error = target_bank - bank
    max_bank_change = max_bank_rate * dt
    if bank_error > max_bank_change:
        bank_change = max_bank_change
    elif bank_error < -max_bank_change:
        bank_change = -max_bank_change
    else:
        bank_change = bank_error
    new_bank = bank + bank_change

    # Clamp bank angle
    if new_bank > max_bank:
        new_bank = max_bank
    elif new_bank < -max_bank:
        new_bank = -max_bank

    # Calculate airspeed (ground speed minus wind)
    airspeed_x = vx - wind_x
    airspeed_y = vy - wind_y
    airspeed = np.hypot(airspeed_x, airspeed_y)

    initial_airspeed = airspeed
    # Speed control via pitch
    target_speed = v_best_ld + pitch_cmd * 10.0
    if target_speed < v_stall + 2.0:
        target_speed = v_stall + 2.0
    elif target_speed > v_ne - 10.0:
        target_speed = v_ne - 10.0

    # Smooth speed change
    speed_error = target_speed - airspeed
    speed_change = speed_error * 0.5
    limit = command_acceleration if command_acceleration > 0.0 else (0.8 if energy_exchange else 2.0)
    if speed_change > limit:
        speed_change = limit
    elif speed_change < -limit:
        speed_change = -limit
    speed_change *= dt

    # This point-mass model only flies coordinated glides. Limit the achieved bank
    # to the available lift, then use that bank and speed for both curvature and drag.
    airspeed = max(0.0, airspeed + speed_change)
    new_bank = _supported_bank(new_bank, airspeed, mass, wing_area, rho, g, cl_max)

    # Calculate turn rate: omega = g * tan(bank) / V
    if airspeed > 1.0:
        turn_rate = g * np.tan(new_bank) / airspeed
    else:
        turn_rate = 0.0

    # Calculate new heading
    new_heading = heading + turn_rate * dt
    two_pi = 2.0 * np.pi
    while new_heading >= two_pi:
        new_heading -= two_pi
    while new_heading < 0.0:
        new_heading += two_pi

    # Calculate sink rate
    if airspeed < v_stall:
        sink = 5.0 + (v_stall - airspeed) * 2.0
    else:
        # Load factor in coordinated turn
        cos_bank = np.cos(new_bank)
        if cos_bank < 0.1:
            cos_bank = 0.1
        load_factor = 1.0 / cos_bank

        # Lift coefficient
        q = 0.5 * rho * airspeed * airspeed
        lift_required = mass * g * load_factor
        cl = lift_required / (q * wing_area)
        if cl > cl_max:
            cl = cl_max

        # Drag coefficient (quadratic polar)
        cd = cd0 + k * cl * cl

        # L/D ratio
        if cl > 0.0:
            ld = cl / cd
        else:
            ld = 1.0

        # Sink rate
        sink = airspeed / ld * load_factor
        if sink < 0.1:
            sink = 0.1

    # Net vertical velocity (thermal lift + wind turbulence - sink)
    new_vz = thermal_lift + wind_z - sink

    # Calculate new horizontal velocity components
    new_vx = airspeed * np.sin(new_heading) + wind_x
    new_vy = airspeed * np.cos(new_heading) + wind_y

    # Update position (trapezoidal integration)
    new_x = x + (vx + new_vx) * 0.5 * dt
    new_y = y + (vy + new_vy) * 0.5 * dt
    new_alt = alt + (vz + new_vz) * 0.5 * dt

    if energy_exchange:
        # Integrate the total-energy height budget over this time step. Speeding up
        # spends height and slowing down returns at most the kinetic energy removed.
        exchange = (airspeed**2 - initial_airspeed**2) / (2.0 * g)
        new_alt = alt + new_vz * dt - exchange
        new_vz -= exchange / dt

    if new_alt < 0.0:
        new_alt = 0.0

    # Calculate rates
    new_roll_rate = (new_bank - bank) / dt
    new_yaw_rate = turn_rate

    return (new_x, new_y, new_alt, new_vx, new_vy, new_vz,
            new_bank, new_heading, new_roll_rate, new_yaw_rate)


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

    # Horizontal air-mass velocity used to convert the stored ground velocity to airspeed.
    wind_x: float = 0.0
    wind_y: float = 0.0

    def copy(self) -> 'GliderState':
        """Create a copy of this state."""
        return GliderState(
            x=self.x, y=self.y, alt=self.alt,
            vx=self.vx, vy=self.vy, vz=self.vz,
            bank=self.bank, pitch=self.pitch, heading=self.heading,
            roll_rate=self.roll_rate, pitch_rate=self.pitch_rate, yaw_rate=self.yaw_rate,
            wind_x=self.wind_x, wind_y=self.wind_y,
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
        """Horizontal air-relative speed used by the point-mass polar and turn model (m/s)."""
        return math.hypot(self.vx - self.wind_x, self.vy - self.wind_y)

    def to_array(self) -> np.ndarray:
        """Convert to full state array [12D]."""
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
        self.energy_exchange = False
        self.acceleration_override = None
        self.dt = dt
        self.altitude_density_correction = altitude_density_correction

    @property
    def command_acceleration(self) -> float:
        """Maximum commanded airspeed change in m/s² for this speed response."""
        if self.acceleration_override is not None:
            return self.acceleration_override
        return 0.8 if self.energy_exchange else 2.0

    def use_headline_polar(self):
        """Alternative still-air polar matching ASK-21 headline figures at an assumed 500 kg."""
        ld, min_sink, nominal_mass = 34.0, .65, 500.0
        # w(V) = A*V^3 + B/V, best L/D = 1/(2 sqrt(A*B)).
        # At minimum sink B/V = 3*A*V^3.
        v_min = min_sink * ld * math.sqrt(3.) / 2.
        a = min_sink/(4.*v_min**3)
        b = 1./(4.*ld**2*a)
        self.CD0 = a*2.*nominal_mass*self.G/(self.RHO*self.WING_AREA)
        self.K = b*self.RHO*self.WING_AREA/(2.*nominal_mass*self.G)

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

        bank_angle = self.supported_bank(bank_angle, airspeed)
        # Load factor in coordinated turn
        cos_bank = math.cos(bank_angle)
        if cos_bank < 0.1:
            cos_bank = 0.1  # Prevent division by zero
        load_factor = 1.0 / cos_bank

        # Calculate coefficients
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

    def supported_bank(self, bank: float, airspeed: float) -> float:
        return _supported_bank(bank, airspeed, self.MASS, self.WING_AREA, self.RHO, self.G, self.CL_MAX)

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
        return self.G * math.tan(self.supported_bank(bank_angle, airspeed)) / airspeed

    def step(
        self,
        state: GliderState,
        bank_cmd: float,
        pitch_cmd: float,
        wind_x: float = 0.0,
        wind_y: float = 0.0,
        wind_z: float = 0.0,
        thermal_lift: float = 0.0,
    ) -> GliderState:
        """
        Advance simulation by one timestep.

        Uses JIT-compiled dynamics for performance.

        Args:
            state: Current glider state
            bank_cmd: Commanded bank angle [-1, 1] -> [-60°, +60°]
            pitch_cmd: Commanded pitch [-1, 1] -> controls speed
            wind_x: Wind velocity east component (m/s)
            wind_y: Wind velocity north component (m/s)
            wind_z: Vertical wind/turbulence component (m/s, positive up)
            thermal_lift: Vertical air motion from thermals (m/s, positive up)

        Returns:
            New state after dt seconds
        """
        # Call JIT-compiled dynamics
        result = _step_dynamics_jit(
            state.x, state.y, state.alt,
            state.vx, state.vy, state.vz,
            state.bank, state.heading,
            float(bank_cmd), float(pitch_cmd),
            wind_x, wind_y, wind_z, thermal_lift,
            self.dt,
            self.MAX_BANK, self.MAX_BANK_RATE,
            self.V_STALL, self.V_NE, self.V_BEST_LD,
            self.CD0, self.K, self.CL_MAX,
            self.MASS, self.WING_AREA, self.RHO, self.G, self.energy_exchange, self.command_acceleration,
        )

        new_x, new_y, new_alt, new_vx, new_vy, new_vz, new_bank, new_heading, new_roll_rate, new_yaw_rate = result

        return GliderState(
            x=new_x,
            y=new_y,
            alt=new_alt,
            wind_x=wind_x, wind_y=wind_y,
            vx=new_vx,
            vy=new_vy,
            vz=new_vz,
            bank=new_bank,
            pitch=state.pitch,
            heading=new_heading,
            roll_rate=new_roll_rate,
            pitch_rate=0.0,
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
