"""
Triangle task geometry for cross-country soaring.

Defines realistic task parameters based on Florida soaring conditions.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math

import numpy as np


@dataclass
class Waypoint:
    """A waypoint (turnpoint) in the task."""
    x: float  # Position x (meters)
    y: float  # Position y (meters)
    radius: float  # Turnpoint cylinder radius (meters)
    name: str = ""
    is_start: bool = False
    is_finish: bool = False

    def distance_to(self, x: float, y: float) -> float:
        """Calculate distance from position to waypoint center."""
        dx = x - self.x
        dy = y - self.y
        return math.sqrt(dx * dx + dy * dy)

    def bearing_from(self, x: float, y: float) -> float:
        """Calculate bearing from position to waypoint (radians)."""
        dx = self.x - x
        dy = self.y - y
        return math.atan2(dx, dy)  # 0 = north, positive = east

    def is_reached(self, x: float, y: float) -> bool:
        """Check if position is within turnpoint cylinder."""
        return self.distance_to(x, y) <= self.radius


@dataclass
class TriangleTask:
    """
    Triangle task configuration.

    Realistic Florida scales:
    - Total distance: 50-200 km
    - Start cylinder: 3000m radius
    - Turn cylinders: 500m radius
    - Finish cylinder: 3000m radius
    """

    waypoints: List[Waypoint] = field(default_factory=list)
    total_distance: float = 0.0  # Total task distance (meters)
    current_waypoint_idx: int = 0
    started: bool = False
    finished: bool = False
    start_time: Optional[float] = None
    finish_time: Optional[float] = None

    # Task parameters
    START_RADIUS = 3000.0  # meters
    TURN_RADIUS = 500.0  # meters
    FINISH_RADIUS = 3000.0  # meters
    MIN_START_ALT = 300.0  # meters

    # Cached distances (for performance)
    _leg_distances: List[float] = field(default_factory=list)
    _cumulative_distances: List[float] = field(default_factory=list)
    _last_x: float = 0.0
    _last_y: float = 0.0

    def __post_init__(self):
        """Pre-compute distances after initialization."""
        if self.waypoints:
            self._precompute_distances()

    def _precompute_distances(self):
        """Pre-compute cumulative distances from each waypoint to finish."""
        self._leg_distances = []

        # Compute leg distances
        for i in range(len(self.waypoints) - 1):
            wp1 = self.waypoints[i]
            wp2 = self.waypoints[i + 1]
            dx = wp2.x - wp1.x
            dy = wp2.y - wp1.y
            self._leg_distances.append(math.sqrt(dx * dx + dy * dy))

        # Compute cumulative remaining distance from each waypoint
        # For waypoint i, remaining = sum of legs from i to end
        # E.g., for 4 waypoints (Start, TP1, TP2, Finish) with 3 legs:
        # - wp0 (Start): leg0 + leg1 + leg2
        # - wp1 (TP1): leg1 + leg2
        # - wp2 (TP2): leg2
        # - wp3 (Finish): 0
        n_waypoints = len(self.waypoints)
        self._cumulative_distances = [0.0] * n_waypoints

        cumulative = 0.0
        for i in range(n_waypoints - 2, -1, -1):  # Iterate backwards from second-to-last
            cumulative += self._leg_distances[i]
            self._cumulative_distances[i] = cumulative

    @classmethod
    def create_triangle(
        cls,
        center_x: float = 0.0,
        center_y: float = 0.0,
        leg_distance_km: float = 50.0,
        rotation: float = 0.0,  # Task rotation (radians)
    ) -> 'TriangleTask':
        """
        Create an equilateral triangle task.

        Args:
            center_x: Task center x (meters)
            center_y: Task center y (meters)
            leg_distance_km: Distance of each leg (km)
            rotation: Task rotation angle (radians)

        Returns:
            Configured TriangleTask
        """
        leg_distance = leg_distance_km * 1000  # Convert to meters

        # Equilateral triangle vertices
        # Start at south, go clockwise
        angles = [
            rotation + math.pi,  # South (start)
            rotation + math.pi / 3,  # Northeast
            rotation - math.pi / 3,  # Northwest
        ]

        # Distance from center to vertices for equilateral triangle
        r = leg_distance / math.sqrt(3)

        waypoints = []

        # Start/Finish point
        start_x = center_x + r * math.sin(angles[0])
        start_y = center_y + r * math.cos(angles[0])
        waypoints.append(Waypoint(
            x=start_x,
            y=start_y,
            radius=cls.START_RADIUS,
            name="Start",
            is_start=True,
        ))

        # Turnpoint 1
        tp1_x = center_x + r * math.sin(angles[1])
        tp1_y = center_y + r * math.cos(angles[1])
        waypoints.append(Waypoint(
            x=tp1_x,
            y=tp1_y,
            radius=cls.TURN_RADIUS,
            name="TP1",
        ))

        # Turnpoint 2
        tp2_x = center_x + r * math.sin(angles[2])
        tp2_y = center_y + r * math.cos(angles[2])
        waypoints.append(Waypoint(
            x=tp2_x,
            y=tp2_y,
            radius=cls.TURN_RADIUS,
            name="TP2",
        ))

        # Finish (same as start)
        waypoints.append(Waypoint(
            x=start_x,
            y=start_y,
            radius=cls.FINISH_RADIUS,
            name="Finish",
            is_finish=True,
        ))

        total_distance = 3 * leg_distance

        task = cls(
            waypoints=waypoints,
            total_distance=total_distance,
            current_waypoint_idx=0,
        )
        task._precompute_distances()
        return task

    @classmethod
    def create_out_and_return(
        cls,
        start_x: float = 0.0,
        start_y: float = 0.0,
        distance_km: float = 50.0,
        heading: float = 0.0,  # radians
    ) -> 'TriangleTask':
        """
        Create an out-and-return task.

        Args:
            start_x: Start position x (meters)
            start_y: Start position y (meters)
            distance_km: One-way distance (km)
            heading: Outbound heading (radians)

        Returns:
            Configured TriangleTask
        """
        distance = distance_km * 1000

        waypoints = []

        # Start
        waypoints.append(Waypoint(
            x=start_x,
            y=start_y,
            radius=cls.START_RADIUS,
            name="Start",
            is_start=True,
        ))

        # Turnpoint
        tp_x = start_x + distance * math.sin(heading)
        tp_y = start_y + distance * math.cos(heading)
        waypoints.append(Waypoint(
            x=tp_x,
            y=tp_y,
            radius=cls.TURN_RADIUS,
            name="TP",
        ))

        # Finish (same as start)
        waypoints.append(Waypoint(
            x=start_x,
            y=start_y,
            radius=cls.FINISH_RADIUS,
            name="Finish",
            is_finish=True,
        ))

        task = cls(
            waypoints=waypoints,
            total_distance=2 * distance,
            current_waypoint_idx=0,
        )
        task._precompute_distances()
        return task

    def reset(self):
        """Reset task state for new attempt."""
        self.current_waypoint_idx = 0
        self.started = False
        self.finished = False
        self.start_time = None
        self.finish_time = None

    @property
    def current_waypoint(self) -> Optional[Waypoint]:
        """Get current target waypoint."""
        if self.current_waypoint_idx >= len(self.waypoints):
            return None
        return self.waypoints[self.current_waypoint_idx]

    @property
    def remaining_distance(self) -> float:
        """Calculate remaining task distance from current waypoint (O(1) with cache)."""
        if self.finished or self.current_waypoint is None:
            return 0.0

        # O(1) lookup using pre-computed cumulative distances
        idx = self.current_waypoint_idx
        if idx < len(self._cumulative_distances):
            # Just return the cumulative leg distance (same semantics as original)
            return self._cumulative_distances[idx]

        # Fallback if cache not initialized
        remaining = 0.0
        for i in range(self.current_waypoint_idx, len(self.waypoints) - 1):
            wp1 = self.waypoints[i]
            wp2 = self.waypoints[i + 1]
            dx = wp2.x - wp1.x
            dy = wp2.y - wp1.y
            remaining += math.sqrt(dx * dx + dy * dy)
        return remaining

    def distance_to_go(self, x: float, y: float) -> float:
        """
        Continuous remaining task distance (meters): distance to the edge of the
        current waypoint's cylinder plus all legs after it. Unlike
        `remaining_distance`, this decreases smoothly as the glider flies.
        """
        if self.finished or self.current_waypoint is None:
            return 0.0
        wp = self.current_waypoint
        return max(wp.distance_to(x, y) - wp.radius, 0.0) + self.remaining_distance

    def update(
        self,
        x: float,
        y: float,
        alt: float,
        time: float,
    ) -> Tuple[bool, bool, float]:
        """
        Update task state based on position.

        Args:
            x: Current x position (meters)
            y: Current y position (meters)
            alt: Current altitude (meters)
            time: Current simulation time (seconds)

        Returns:
            Tuple of (waypoint_reached, task_finished, distance_progress)
        """
        # Cache position for remaining_distance calculation
        self._last_x = x
        self._last_y = y

        if self.finished:
            return False, True, 0.0

        current = self.current_waypoint
        if current is None:
            return False, True, 0.0

        waypoint_reached = False
        distance_progress = 0.0

        # Check if we've reached current waypoint
        if current.is_reached(x, y):
            if current.is_start and not self.started:
                # Starting requires minimum altitude
                if alt >= self.MIN_START_ALT:
                    self.started = True
                    self.start_time = time
                    self.current_waypoint_idx += 1
                    waypoint_reached = True

            elif current.is_finish and self.started:
                # Task complete!
                self.finished = True
                self.finish_time = time
                waypoint_reached = True

            elif self.started and not current.is_start:
                # Regular turnpoint
                self.current_waypoint_idx += 1
                waypoint_reached = True

        # Calculate progress toward current waypoint
        if self.started and not self.finished and self.current_waypoint:
            # Distance to next waypoint
            dist_to_wp = self.current_waypoint.distance_to(x, y)

            # Previous waypoint
            if self.current_waypoint_idx > 0:
                prev_wp = self.waypoints[self.current_waypoint_idx - 1]
                leg_dist = math.sqrt(
                    (self.current_waypoint.x - prev_wp.x) ** 2 +
                    (self.current_waypoint.y - prev_wp.y) ** 2
                )
                if leg_dist > 0:
                    distance_progress = 1.0 - (dist_to_wp / leg_dist)
                    distance_progress = max(0.0, min(1.0, distance_progress))

        return waypoint_reached, self.finished, distance_progress

    def get_nav_info(self, x: float, y: float) -> dict:
        """
        Get navigation information for current position.

        Returns:
            Dictionary with navigation data
        """
        current = self.current_waypoint
        if current is None:
            return {
                'dist_to_wp': 0.0,
                'bearing_to_wp': 0.0,
                'wp_name': 'None',
                'task_started': self.started,
                'task_finished': self.finished,
            }

        return {
            'dist_to_wp': current.distance_to(x, y),
            'bearing_to_wp': current.bearing_from(x, y),
            'wp_name': current.name,
            'wp_radius': current.radius,
            'task_started': self.started,
            'task_finished': self.finished,
            'remaining_distance': self.remaining_distance,
        }

    def get_task_speed(self) -> Optional[float]:
        """
        Calculate task speed (km/h) if finished.

        Returns:
            Task speed in km/h or None if not finished
        """
        if not self.finished or self.start_time is None or self.finish_time is None:
            return None

        elapsed_time = self.finish_time - self.start_time
        if elapsed_time <= 0:
            return None

        speed_ms = self.total_distance / elapsed_time
        return speed_ms * 3.6  # Convert to km/h

    def get_bounds(self, margin: float = 5000.0) -> Tuple[float, float, float, float]:
        """
        Get task bounding box.

        Args:
            margin: Extra margin around task (meters)

        Returns:
            Tuple of (x_min, y_min, x_max, y_max)
        """
        if not self.waypoints:
            return (-margin, -margin, margin, margin)

        xs = [wp.x for wp in self.waypoints]
        ys = [wp.y for wp in self.waypoints]

        return (
            min(xs) - margin,
            min(ys) - margin,
            max(xs) + margin,
            max(ys) + margin,
        )
