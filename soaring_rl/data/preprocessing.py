"""
Feature engineering and preprocessing for soaring flight data.

Computes derived state features and action labels for imitation learning.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..utils.geometry import latlon_to_local_m, unwrap_angles


@dataclass
class ProcessedFlight:
    """Flight data with computed features for ML."""
    flight_id: int

    # Time (1D)
    t: np.ndarray  # [N] seconds from start

    # Derived features (state array uses a 12D subset)
    x: np.ndarray  # [N] local x position (meters, East)
    y: np.ndarray  # [N] local y position (meters, North)
    alt: np.ndarray  # [N] altitude (meters)
    vx: np.ndarray  # [N] velocity x (m/s)
    vy: np.ndarray  # [N] velocity y (m/s)
    vz: np.ndarray  # [N] vertical velocity (m/s) - same as climb_rate
    bank: np.ndarray  # [N] bank angle (radians)
    pitch: np.ndarray  # [N] pitch proxy (radians)
    roll_rate: np.ndarray  # [N] rate of bank change (rad/s)
    pitch_rate: np.ndarray  # [N] rate of pitch change (rad/s)
    yaw_rate: np.ndarray  # [N] turn rate (rad/s)
    heading: np.ndarray  # [N] heading (radians)
    groundspeed: np.ndarray  # [N] ground speed (m/s)
    dist_to_wp: np.ndarray  # [N] distance to lookahead waypoint (meters)
    bearing_to_wp: np.ndarray  # [N] bearing to lookahead waypoint (radians)

    # Action labels (2D)
    action_bank: np.ndarray  # [N] normalized bank command [-1, 1]
    action_pitch: np.ndarray  # [N] normalized speed command [-1, 1]

    # Thermal labels (for auxiliary task)
    in_thermal: np.ndarray  # [N] binary mask: 1 if in thermal segment

    # Origin for coordinate transforms
    origin_lat: float
    origin_lon: float

    @property
    def n_samples(self) -> int:
        return len(self.t)

    def get_state_array(self) -> np.ndarray:
        """
        Get full state as [N, 12] array.

        State dimensions:
        0-1: x, y (position)
        2: alt (altitude)
        3-5: vx, vy, vz (velocity)
        6-7: roll_rate, yaw_rate (rates)
        8-9: heading, groundspeed (navigation)
        10-11: dist_to_wp, bearing_to_wp (lookahead navigation)
        """
        return np.stack([
            self.x, self.y, self.alt,
            self.vx, self.vy, self.vz,
            self.roll_rate, self.yaw_rate,
            self.heading, self.groundspeed,
            self.dist_to_wp, self.bearing_to_wp
        ], axis=-1).astype(np.float32)

    def get_action_array(self) -> np.ndarray:
        """Get action labels as [N, 2] array."""
        return np.stack([
            self.action_bank, self.action_pitch
        ], axis=-1).astype(np.float32)


class FeatureEngineering:
    """
    Feature engineering for soaring flight data.

    Computes derived features from raw GPS data and generates
    action labels for imitation learning.
    """

    # Physical constants
    G = 9.81  # m/s^2

    # Action normalization ranges
    MAX_BANK_DEG = 60.0  # degrees
    MAX_PITCH_DEG = 15.0  # degrees

    # Speed command mapping (aligns IL action_pitch with RL pitch_cmd)
    V_STALL = 18.0  # m/s (stall speed)
    V_NE = 55.0  # m/s (never exceed)
    V_BEST_LD = 24.0  # m/s (best glide)
    SPEED_CMD_SCALE = 10.0  # m/s per unit pitch_cmd

    def __init__(
        self,
        smoothing_window: int = 5,
        min_groundspeed: float = 5.0,  # m/s, below this we can't estimate bank
        nav_lookahead_s: float = 300.0,  # seconds ahead for navigation features
    ):
        """
        Initialize feature engineering.

        Args:
            smoothing_window: Window size for smoothing derivatives
            min_groundspeed: Minimum groundspeed for bank estimation
            nav_lookahead_s: Time horizon for lookahead waypoint (seconds)
        """
        self.smoothing_window = smoothing_window
        self.min_groundspeed = min_groundspeed
        self.nav_lookahead_s = nav_lookahead_s

    def process_flight(self, flight) -> Optional[ProcessedFlight]:
        """
        Process a FlightData object into features for ML.

        Args:
            flight: FlightData object from loader

        Returns:
            ProcessedFlight with all computed features, or None if invalid
        """
        if flight.n_fixes < 100:
            return None

        t = flight.t.astype(np.float32)
        lat = flight.lat.astype(np.float32)
        lon = flight.lon.astype(np.float32)
        alt = flight.alt_m.astype(np.float32)
        climb_rate = flight.climb_rate.astype(np.float32)
        turn_rate = flight.turn_rate.astype(np.float32)  # deg/s

        # Use first fix as origin
        origin_lat = float(lat[0])
        origin_lon = float(lon[0])

        # Convert to local coordinates
        x, y = latlon_to_local_m(lat, lon, origin_lat, origin_lon)
        x = x.astype(np.float32)
        y = y.astype(np.float32)

        # Compute time deltas (handle irregular sampling)
        dt = np.diff(t, prepend=t[0])
        dt[dt <= 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1.0

        # Compute velocities via finite differences
        vx = np.gradient(x, t)
        vy = np.gradient(y, t)
        vz = climb_rate  # Already computed in data.py

        # Apply smoothing
        vx = self._smooth(vx)
        vy = self._smooth(vy)

        # Compute groundspeed and heading
        groundspeed = np.sqrt(vx**2 + vy**2)
        heading = np.arctan2(vx, vy)  # 0 = North, positive = East

        # Compute bank angle from turn rate
        # For coordinated turn: tan(bank) = v * omega / g
        turn_rate_rad = np.radians(turn_rate)
        bank = np.arctan2(groundspeed * turn_rate_rad, self.G)
        bank = np.clip(bank, -np.radians(self.MAX_BANK_DEG), np.radians(self.MAX_BANK_DEG))

        # Handle low groundspeed (can't estimate bank reliably)
        low_speed_mask = groundspeed < self.min_groundspeed
        bank[low_speed_mask] = 0.0

        # Compute pitch proxy from climb rate and groundspeed
        # pitch ≈ arctan(vz / v_horizontal)
        pitch = np.arctan2(vz, np.maximum(groundspeed, self.min_groundspeed))
        pitch = np.clip(pitch, -np.radians(self.MAX_PITCH_DEG), np.radians(self.MAX_PITCH_DEG))

        # Compute rates
        roll_rate = np.gradient(bank, t)
        pitch_rate = np.gradient(pitch, t)
        yaw_rate = np.radians(turn_rate)

        # Apply smoothing to rates
        roll_rate = self._smooth(roll_rate)
        pitch_rate = self._smooth(pitch_rate)
        yaw_rate = self._smooth(yaw_rate)

        # Compute lookahead navigation features (local waypoint along the track)
        # This produces a nearer-term target more aligned with RL waypoint navigation.
        if self.nav_lookahead_s and self.nav_lookahead_s > 0:
            target_times = t + self.nav_lookahead_s
            target_idx = np.searchsorted(t, target_times, side="left")
            target_idx = np.clip(target_idx, 0, len(t) - 1)
        else:
            target_idx = np.full_like(t, len(t) - 1, dtype=np.int32)

        goal_x = x[target_idx]
        goal_y = y[target_idx]

        dx = goal_x - x
        dy = goal_y - y
        dist_to_wp = np.sqrt(dx**2 + dy**2)
        bearing_to_wp = np.arctan2(dx, dy)

        # Compute action labels (normalized to [-1, 1])
        action_bank = bank / np.radians(self.MAX_BANK_DEG)

        # Map observed speed to RL pitch_cmd scale (speed control)
        target_speed = np.clip(groundspeed, self.V_STALL + 2.0, self.V_NE - 10.0)
        action_pitch = (target_speed - self.V_BEST_LD) / self.SPEED_CMD_SCALE
        action_pitch = np.clip(action_pitch, -1.0, 1.0)

        # Create thermal mask
        in_thermal = self._create_thermal_mask(t, flight.thermals)

        return ProcessedFlight(
            flight_id=flight.flight_id,
            t=t,
            x=x,
            y=y,
            alt=alt,
            vx=vx.astype(np.float32),
            vy=vy.astype(np.float32),
            vz=vz,
            bank=bank.astype(np.float32),
            pitch=pitch.astype(np.float32),
            roll_rate=roll_rate.astype(np.float32),
            pitch_rate=pitch_rate.astype(np.float32),
            yaw_rate=yaw_rate.astype(np.float32),
            heading=heading.astype(np.float32),
            groundspeed=groundspeed.astype(np.float32),
            dist_to_wp=dist_to_wp.astype(np.float32),
            bearing_to_wp=bearing_to_wp.astype(np.float32),
            action_bank=action_bank.astype(np.float32),
            action_pitch=action_pitch.astype(np.float32),
            in_thermal=in_thermal,
            origin_lat=origin_lat,
            origin_lon=origin_lon,
        )

    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        """Apply moving average smoothing."""
        if self.smoothing_window < 3:
            return arr
        kernel = np.ones(self.smoothing_window) / self.smoothing_window
        return np.convolve(arr, kernel, mode='same')

    def _create_thermal_mask(self, t: np.ndarray, thermals: list) -> np.ndarray:
        """Create binary mask indicating thermal segments."""
        mask = np.zeros(len(t), dtype=np.float32)
        for thermal in thermals:
            start_idx = np.searchsorted(t, thermal.start_t)
            end_idx = np.searchsorted(t, thermal.end_t)
            mask[start_idx:end_idx] = 1.0
        return mask


class StateNormalizer:
    """
    Normalize state features to zero mean and unit variance.

    Fitted on training data and applied to all splits.
    """

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.fitted = False

    def fit(self, states: np.ndarray):
        """
        Fit normalizer on training data.

        Args:
            states: [N, D] array of state features
        """
        self.mean = np.mean(states, axis=0)
        self.std = np.std(states, axis=0)
        # Avoid division by zero
        self.std[self.std < 1e-6] = 1.0
        self.fitted = True

    def transform(self, states: np.ndarray) -> np.ndarray:
        """
        Normalize states.

        Args:
            states: [N, D] or [B, T, D] array

        Returns:
            Normalized states
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first.")
        return (states - self.mean) / self.std

    def inverse_transform(self, states: np.ndarray) -> np.ndarray:
        """
        Denormalize states.

        Args:
            states: Normalized [N, D] or [B, T, D] array

        Returns:
            Original scale states
        """
        if not self.fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first.")
        return states * self.std + self.mean

    def save(self, path: str):
        """Save normalizer parameters."""
        np.savez(path, mean=self.mean, std=self.std)

    def load(self, path: str):
        """Load normalizer parameters."""
        data = np.load(path)
        self.mean = data['mean']
        self.std = data['std']
        self.fitted = True
