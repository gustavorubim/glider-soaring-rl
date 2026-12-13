import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/overnight"))
from track_statistics import igc_points, track_metrics  # noqa: E402


def test_igc_validity_midnight_and_altitude_fallback():
    def b(clock, lat, valid, alt):
        return f"B{clock}{lat}N00000000E{valid}00000{alt:05d}"

    body = "\n".join(
        [
            b("235955", "5000000", "A", 1000),
            b("235958", "5000000", "V", 8500),
            b("000000", "5000001", "A", 1020),
        ]
    )
    points, source = igc_points(body.encode("ascii"))
    assert source == "GNSS"
    assert np.diff(points[:, 0]).tolist() == [5]
    assert points[:, 3].tolist() == [1000, 1020]
    assert points[-1, 2] > points[0, 2]


def test_shared_detector_recovers_known_orbit_and_straight_speed():
    t = np.arange(6101, dtype=float)
    c = np.maximum(t - 2000, 0)
    speed = 25.0
    period = 40.0
    omega = 2 * np.pi / period
    x = np.where(t <= 2000, speed * t, 50000 + speed / omega * np.sin(omega * c))
    y = np.where(t <= 2000, 0, speed / omega * (1 - np.cos(omega * c)))
    z = np.where(t <= 2000, 2200 - 0.7 * t, 800 + 0.8 * c)
    rec, status = track_metrics(np.column_stack([t, x, y, z]))
    assert status == "accepted"
    assert rec["revolution_s"] == pytest.approx(period, abs=0.2)
    assert rec["straight_ground_kmh"] == pytest.approx(90, abs=0.1)
    assert rec["rising_circle_mps"] == pytest.approx(0.8, abs=0.01)
    assert 69 < rec["circling_pct"] < 76
    assert track_metrics(np.column_stack([t, x, y, z])[:500])[1] == "shorter than one hour"
