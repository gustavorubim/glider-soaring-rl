"""
Thermal loader for querying thermals from the WeGlide database.

Loads thermal data aligned with weather data timestamps.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .grid_alignment import ThermalInfo


@dataclass
class FlightDate:
    """Flight date with metadata."""
    date: str  # YYYY-MM-DD
    flight_ids: List[int]
    thermal_count: int


class ThermalLoader:
    """
    Load thermal data from WeGlide SQLite database.

    Queries thermals by date for alignment with ERA5 weather data.

    Usage:
        loader = ThermalLoader("fl_weglide.sqlite")
        dates = loader.get_dates_with_thermals()
        thermals = loader.get_thermals_for_date("2024-03-15")
    """

    def __init__(self, db_path: str = "fl_weglide.sqlite"):
        """
        Initialize thermal loader.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get a new database connection."""
        return sqlite3.connect(str(self.db_path))

    def get_dates_with_thermals(self) -> List[FlightDate]:
        """
        Get all unique dates that have thermal observations.

        Returns:
            List of FlightDate objects with date, flight IDs, and thermal count
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute("""
                SELECT f.date, f.flight_id, COUNT(t.idx) as thermal_count
                FROM flights f
                JOIN thermals t ON f.flight_id = t.flight_id
                WHERE f.in_florida = 1 AND f.date IS NOT NULL
                GROUP BY f.flight_id
                ORDER BY f.date
            """)

            # Group by date
            date_map = {}
            for row in cursor.fetchall():
                date, flight_id, thermal_count = row
                if date not in date_map:
                    date_map[date] = FlightDate(
                        date=date,
                        flight_ids=[],
                        thermal_count=0,
                    )
                date_map[date].flight_ids.append(flight_id)
                date_map[date].thermal_count += thermal_count

            return list(date_map.values())
        finally:
            conn.close()

    def get_unique_dates(self) -> List[str]:
        """
        Get list of unique dates with thermal observations.

        Returns:
            List of date strings in YYYY-MM-DD format
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute("""
                SELECT DISTINCT f.date
                FROM flights f
                JOIN thermals t ON f.flight_id = t.flight_id
                WHERE f.in_florida = 1 AND f.date IS NOT NULL
                ORDER BY f.date
            """)
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_thermals_for_date(
        self,
        date: str,
        hour_filter: Optional[Tuple[int, int]] = None,
    ) -> List[ThermalInfo]:
        """
        Get all thermals for a specific date.

        Args:
            date: Date in YYYY-MM-DD format
            hour_filter: Optional (start_hour, end_hour) UTC filter

        Returns:
            List of ThermalInfo objects
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute("""
                SELECT
                    t.flight_id,
                    t.idx,
                    t.start_t,
                    t.end_t,
                    t.center_lat,
                    t.center_lon,
                    t.radius_m,
                    t.avg_climb,
                    t.net_gain
                FROM thermals t
                JOIN flights f ON t.flight_id = f.flight_id
                WHERE f.date = ? AND f.in_florida = 1
                ORDER BY t.flight_id, t.start_t
            """, (date,))

            thermals = []
            for row in cursor.fetchall():
                flight_id, _idx, start_t, end_t, center_lat, center_lon, radius_m, avg_climb, net_gain = row

                # Apply hour filter if specified
                if hour_filter is not None:
                    # Convert start_t (seconds from midnight) to hours
                    start_hour = start_t // 3600
                    if start_hour < hour_filter[0] or start_hour > hour_filter[1]:
                        continue

                thermals.append(ThermalInfo(
                    center_lat=center_lat,
                    center_lon=center_lon,
                    avg_climb=avg_climb or 0.0,
                    radius_m=radius_m or 500.0,
                    net_gain=net_gain or 0.0,
                    start_t=start_t,
                    end_t=end_t,
                    flight_id=flight_id,
                ))

            return thermals
        finally:
            conn.close()

    def get_thermals_for_hour(
        self,
        date: str,
        hour: int,
        window_minutes: int = 60,
    ) -> List[ThermalInfo]:
        """
        Get thermals active around a specific hour.

        Args:
            date: Date in YYYY-MM-DD format
            hour: Hour in UTC (0-23)
            window_minutes: Time window around the hour (±minutes)

        Returns:
            List of ThermalInfo objects active during the time window
        """
        conn = self._get_connection()
        try:
            # Calculate time range in seconds from midnight
            center_seconds = hour * 3600
            window_seconds = window_minutes * 60
            min_seconds = center_seconds - window_seconds
            max_seconds = center_seconds + window_seconds

            cursor = conn.execute("""
                SELECT
                    t.flight_id,
                    t.idx,
                    t.start_t,
                    t.end_t,
                    t.center_lat,
                    t.center_lon,
                    t.radius_m,
                    t.avg_climb,
                    t.net_gain
                FROM thermals t
                JOIN flights f ON t.flight_id = f.flight_id
                WHERE f.date = ? AND f.in_florida = 1
                    AND t.start_t <= ? AND t.end_t >= ?
                ORDER BY t.flight_id, t.start_t
            """, (date, max_seconds, min_seconds))

            thermals = []
            for row in cursor.fetchall():
                flight_id, _idx, start_t, end_t, center_lat, center_lon, radius_m, avg_climb, net_gain = row

                thermals.append(ThermalInfo(
                    center_lat=center_lat,
                    center_lon=center_lon,
                    avg_climb=avg_climb or 0.0,
                    radius_m=radius_m or 500.0,
                    net_gain=net_gain or 0.0,
                    start_t=start_t,
                    end_t=end_t,
                    flight_id=flight_id,
                ))

            return thermals
        finally:
            conn.close()

    def get_thermal_statistics(self) -> dict:
        """
        Get aggregate thermal statistics.

        Returns:
            Dictionary with count, radius, and strength statistics
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute("""
                SELECT
                    COUNT(*) as count,
                    AVG(radius_m) as radius_mean,
                    AVG(avg_climb) as strength_mean,
                    MIN(radius_m) as radius_min,
                    MAX(radius_m) as radius_max,
                    MIN(avg_climb) as strength_min,
                    MAX(avg_climb) as strength_max
                FROM thermals t
                JOIN flights f ON t.flight_id = f.flight_id
                WHERE f.in_florida = 1
            """)

            row = cursor.fetchone()
            return {
                "count": row[0],
                "radius_mean": row[1],
                "strength_mean": row[2],
                "radius_min": row[3],
                "radius_max": row[4],
                "strength_min": row[5],
                "strength_max": row[6],
            }
        finally:
            conn.close()

    def get_thermal_count_by_date(self) -> dict:
        """
        Get thermal count per date.

        Returns:
            Dictionary mapping date -> thermal count
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute("""
                SELECT f.date, COUNT(t.idx) as count
                FROM flights f
                JOIN thermals t ON f.flight_id = t.flight_id
                WHERE f.in_florida = 1 AND f.date IS NOT NULL
                GROUP BY f.date
                ORDER BY f.date
            """)

            return {row[0]: row[1] for row in cursor.fetchall()}
        finally:
            conn.close()
