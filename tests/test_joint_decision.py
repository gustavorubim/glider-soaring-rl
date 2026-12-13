import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.joint_decision import align, common_flights  # noqa: E402


def test_joint_times_use_same_courses_even_when_one_more_pilot_did_not_finish():
    a = dict(
        panel="core",
        condition="boss",
        seed="1",
        fingerprint="one",
        outcome="finished",
        seconds=600,
        circle_s=60,
        straight_s=300,
        km=12,
    )
    b = dict(a, seed="2", fingerprint="two", seconds=3600)
    groups = {
        "cap": [a, b],
        "a": [dict(a, seconds=300), b],
        "b": [a, dict(b, outcome="landed_out")],
    }
    result = common_flights(align(groups))
    assert result["cap"]["n"] == 1 and result["cap"]["mean_elapsed_min"] == 10
    assert result["a"]["mean_elapsed_min"] == 5
    groups["b"][0] = dict(a, fingerprint="other")
    with pytest.raises(ValueError, match="unmatched"):
        align(groups)
