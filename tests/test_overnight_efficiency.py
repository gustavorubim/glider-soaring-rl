import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.efficiency import shared_efficiency  # noqa: E402


def test_efficiency_uses_only_identical_shared_finishes():
    a = dict(
        condition="course",
        seed="1",
        fingerprint="same",
        outcome="finished",
        seconds=3600,
        circle_s=180,
        straight_s=1800,
        km=60,
        path_km=72,
        min_alt=420,
    )
    b = dict(a, seconds=3000, circle_s=120, straight_s=1800, path_km=68, min_alt=400)
    land = dict(a, seed="2", outcome="landed_out")
    result = shared_efficiency([a, land], [b, dict(b, seed="2")])
    assert result == pytest.approx(
        dict(
            common_finishes=1,
            faster=1,
            tied=0,
            slower=0,
            median_elapsed_ratio=5 / 6,
            elapsed_min_delta=-10,
            circling_min_delta=-1,
            straight_share_delta_pp=10,
            course_speed_delta_kmh=12,
            flown_km_delta=-4,
            minimum_alt_delta_m=-20,
        )
    )
    assert shared_efficiency([land], [land])["elapsed_min_delta"] is None
    with pytest.raises(ValueError, match="differs"):
        shared_efficiency([a], [dict(b, fingerprint="different")])
