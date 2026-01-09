"""
Flight data loader for WeGlide SQLite database.

Loads flights, fixes, and thermal data for imitation learning.
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class ThermalData:
    """Detected thermal segment data."""
    idx: int
    start_t: int
    end_t: int
    direction: int  # +1 right, -1 left
    center_lat: float
    center_lon: float
    radius_m: float
    avg_climb: float
    net_gain: float
    turns: float


@dataclass
class FlightData:
    """Complete flight data including fixes and thermals."""
    flight_id: int
    date: str
    pilot: Optional[str]
    in_florida: bool

    # GPS fixes as numpy arrays
    t: np.ndarray  # Time in seconds from start
    lat: np.ndarray  # Latitude in degrees
    lon: np.ndarray  # Longitude in degrees
    alt_m: np.ndarray  # Altitude in meters
    climb_rate: np.ndarray  # Vertical speed in m/s
    turn_rate: np.ndarray  # Turn rate in deg/s

    # Detected thermals
    thermals: list[ThermalData] = field(default_factory=list)

    # Task data (if available)
    task_waypoints: list[tuple[float, float]] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        """Flight duration in seconds."""
        if len(self.t) > 0:
            return float(self.t[-1] - self.t[0])
        return 0.0

    @property
    def n_fixes(self) -> int:
        """Number of GPS fixes."""
        return len(self.t)

    @property
    def n_thermals(self) -> int:
        """Number of detected thermals."""
        return len(self.thermals)


@dataclass
class ThermalStatistics:
    """Aggregate statistics for thermal calibration."""
    count: int
    radius_mean: float
    radius_std: float
    radius_min: float
    radius_max: float
    strength_mean: float
    strength_std: float
    strength_min: float
    strength_max: float
    turns_mean: float


class FlightDataLoader:
    """
    Load flight data from WeGlide SQLite database.

    Usage:
        loader = FlightDataLoader("fl_weglide.sqlite")
        flight = loader.load_flight(12345)
        all_flights = loader.load_all_florida_flights()
        stats = loader.get_thermal_statistics()
    """

    def __init__(self, db_path: str = "fl_weglide.sqlite"):
        """
        Initialize loader with database path.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get a new database connection."""
        return sqlite3.connect(str(self.db_path))

    def load_flight(self, flight_id: int) -> Optional[FlightData]:
        """
        Load a single flight with all fixes and thermals.

        Args:
            flight_id: WeGlide flight ID

        Returns:
            FlightData object or None if not found
        """
        conn = self._get_connection()
        try:
            # Load flight metadata
            cursor = conn.execute(
                "SELECT flight_id, date, pilot, in_florida FROM flights WHERE flight_id = ?",
                (flight_id,)
            )
            row = cursor.fetchone()
            if row is None:
                return None

            flight_id, date, pilot, in_florida = row

            # Load fixes
            cursor = conn.execute(
                """SELECT t, lat, lon, alt_m, climb_rate, turn_rate
                   FROM fixes WHERE flight_id = ? ORDER BY t""",
                (flight_id,)
            )
            fixes = cursor.fetchall()

            if not fixes:
                return None

            # Convert to numpy arrays
            t = np.array([f[0] for f in fixes], dtype=np.int32)
            lat = np.array([f[1] for f in fixes], dtype=np.float32)
            lon = np.array([f[2] for f in fixes], dtype=np.float32)
            alt_m = np.array([f[3] for f in fixes], dtype=np.float32)
            climb_rate = np.array([f[4] if f[4] is not None else 0.0 for f in fixes], dtype=np.float32)
            turn_rate = np.array([f[5] if f[5] is not None else 0.0 for f in fixes], dtype=np.float32)

            # Load thermals
            cursor = conn.execute(
                """SELECT idx, start_t, end_t, direction, center_lat, center_lon,
                          radius_m, avg_climb, net_gain, turns
                   FROM thermals WHERE flight_id = ? ORDER BY idx""",
                (flight_id,)
            )
            thermals = [
                ThermalData(
                    idx=r[0], start_t=r[1], end_t=r[2], direction=r[3],
                    center_lat=r[4], center_lon=r[5], radius_m=r[6],
                    avg_climb=r[7], net_gain=r[8], turns=r[9]
                )
                for r in cursor.fetchall()
            ]

            return FlightData(
                flight_id=flight_id,
                date=date or "",
                pilot=pilot,
                in_florida=bool(in_florida),
                t=t,
                lat=lat,
                lon=lon,
                alt_m=alt_m,
                climb_rate=climb_rate,
                turn_rate=turn_rate,
                thermals=thermals,
            )
        finally:
            conn.close()

    def get_florida_flight_ids(self) -> list[int]:
        """
        Get all Florida flight IDs.

        Returns:
            List of flight IDs for flights in Florida
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT flight_id FROM flights WHERE in_florida = 1 ORDER BY flight_id"
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def load_all_florida_flights(self, max_flights: Optional[int] = None) -> list[FlightData]:
        """
        Load all Florida flights.

        Args:
            max_flights: Maximum number of flights to load (for testing)

        Returns:
            List of FlightData objects
        """
        flight_ids = self.get_florida_flight_ids()
        if max_flights:
            flight_ids = flight_ids[:max_flights]

        flights = []
        for fid in flight_ids:
            flight = self.load_flight(fid)
            if flight is not None and flight.n_fixes > 100:  # Filter very short flights
                flights.append(flight)

        return flights

    def get_thermal_statistics(self) -> ThermalStatistics:
        """
        Compute aggregate thermal statistics for environment calibration.

        Returns:
            ThermalStatistics with radius and strength distributions
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """SELECT radius_m, avg_climb, turns FROM thermals t
                   JOIN flights f ON t.flight_id = f.flight_id
                   WHERE f.in_florida = 1"""
            )
            rows = cursor.fetchall()

            if not rows:
                raise ValueError("No thermals found in database")

            radii = np.array([r[0] for r in rows if r[0] is not None and r[0] > 0])
            strengths = np.array([r[1] for r in rows if r[1] is not None])
            turns = np.array([abs(r[2]) for r in rows if r[2] is not None])

            return ThermalStatistics(
                count=len(rows),
                radius_mean=float(np.mean(radii)),
                radius_std=float(np.std(radii)),
                radius_min=float(np.min(radii)),
                radius_max=float(np.max(radii)),
                strength_mean=float(np.mean(strengths)),
                strength_std=float(np.std(strengths)),
                strength_min=float(np.min(strengths)),
                strength_max=float(np.max(strengths)),
                turns_mean=float(np.mean(turns)),
            )
        finally:
            conn.close()

    def get_flight_count(self) -> dict[str, int]:
        """
        Get flight counts by category.

        Returns:
            Dictionary with total, florida, and with_thermals counts
        """
        conn = self._get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]
            florida = conn.execute(
                "SELECT COUNT(*) FROM flights WHERE in_florida = 1"
            ).fetchone()[0]
            with_thermals = conn.execute(
                """SELECT COUNT(DISTINCT f.flight_id) FROM flights f
                   JOIN thermals t ON f.flight_id = t.flight_id
                   WHERE f.in_florida = 1"""
            ).fetchone()[0]

            return {
                "total": total,
                "florida": florida,
                "with_thermals": with_thermals,
            }
        finally:
            conn.close()
