"""
Reward shaping utilities for soaring RL.

The main reward logic is in SoaringEnv._compute_reward().
This module provides additional reward utilities and wrappers.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class SoaringReward:
    """
    Configurable reward weights for soaring task.

    Adjust weights to change agent behavior priorities.
    """

    # Progress toward waypoints
    distance_weight: float = 1.5

    # Thermal exploitation (climbing in lift)
    thermal_weight: float = 0.4

    # Speed efficiency (MacCready theory)
    efficiency_weight: float = 0.1

    # Safety (altitude margin)
    safety_weight: float = 0.1

    # Bonus rewards
    waypoint_bonus: float = 50.0
    completion_bonus: float = 500.0
    crash_penalty: float = -100.0

    def compute(
        self,
        dist_progress: float,
        thermal_lift: float,
        climb_rate: float,
        groundspeed: float,
        altitude: float,
        min_altitude: float,
        bank_angle: float,
        waypoint_reached: bool = False,
        task_finished: bool = False,
        crashed: bool = False,
    ) -> float:
        """
        Compute shaped reward.

        Args:
            dist_progress: Distance closed to waypoint (meters)
            thermal_lift: Thermal lift at position (m/s)
            climb_rate: Actual climb rate (m/s)
            groundspeed: Ground speed (m/s)
            altitude: Current altitude (m)
            min_altitude: Minimum safe altitude (m)
            bank_angle: Current bank angle (rad)
            waypoint_reached: Just reached a waypoint
            task_finished: Just completed task
            crashed: Just crashed

        Returns:
            Total reward
        """
        reward = 0.0

        # 1. Distance progress
        reward += self.distance_weight * (dist_progress / 100.0)

        # 2. Thermal exploitation
        if thermal_lift > 0.5:
            climb_reward = min(climb_rate / 2.0, 1.0)
            reward += self.thermal_weight * climb_reward

            # Bonus for circling in thermals
            if abs(bank_angle) > 0.3:
                reward += 0.05

        # 3. Efficiency
        if thermal_lift < 0.5:
            speed_factor = min(groundspeed / 30.0, 1.5)
            reward += self.efficiency_weight * speed_factor * 0.1
        else:
            if groundspeed < 25.0:
                reward += 0.05

        # 4. Safety
        alt_margin = (altitude - min_altitude) / 1000.0
        if alt_margin < 0.5:
            reward -= self.safety_weight * (0.5 - alt_margin)
        elif alt_margin > 1.0:
            reward += 0.02

        # Bonuses
        if waypoint_reached:
            reward += self.waypoint_bonus

        if task_finished:
            reward += self.completion_bonus

        if crashed:
            reward += self.crash_penalty

        return reward

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'distance_weight': self.distance_weight,
            'thermal_weight': self.thermal_weight,
            'efficiency_weight': self.efficiency_weight,
            'safety_weight': self.safety_weight,
            'waypoint_bonus': self.waypoint_bonus,
            'completion_bonus': self.completion_bonus,
            'crash_penalty': self.crash_penalty,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> 'SoaringReward':
        """Create from dictionary."""
        return cls(**d)


def compute_maccready_speed(
    expected_climb: float,
    sink_rate_fn,
    v_min: float = 20.0,
    v_max: float = 50.0,
) -> float:
    """
    Compute optimal inter-thermal cruise speed (MacCready theory).

    Args:
        expected_climb: Expected climb rate in next thermal (m/s)
        sink_rate_fn: Function mapping airspeed to sink rate
        v_min: Minimum airspeed (m/s)
        v_max: Maximum airspeed (m/s)

    Returns:
        Optimal cruise speed (m/s)
    """
    # Simple approximation: higher expected climb -> faster cruise
    # Full solution requires solving tangent line to polar

    best_v = v_min
    best_ratio = 0

    for v in np.linspace(v_min, v_max, 30):
        sink = sink_rate_fn(v)
        # Cross-country speed = V * (mc - sink) / mc
        # where mc is MacCready setting (expected climb)
        if expected_climb > 0:
            ratio = v * (expected_climb - sink) / expected_climb
            if ratio > best_ratio:
                best_ratio = ratio
                best_v = v

    return best_v
