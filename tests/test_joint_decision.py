import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.joint_decision import align, common_flights  # noqa: E402
from overnight.witnesses import witnessed  # noqa: E402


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


def test_observed_solvability_counts_complementary_flights_without_claiming_a_single_pilot():
    a = dict(condition="ordinary", seed="1", fingerprint="a", outcome="finished", safe=1)
    b = dict(a, seed="2", fingerprint="b", outcome="landed_out", safe=0)
    c = dict(b, seed="3", fingerprint="c")
    result = witnessed(
        {
            "cap": [a, b, c],
            "other": [dict(a, outcome="timeout", safe=0), dict(b, outcome="finished"), c],
        }
    )
    assert result["one_or_more_finished"] == 2 and result["one_or_more_safe_finishes"] == 1
    assert result["per_policy"]["cap"]["missed_with_a_witness"] == 1
    assert result["per_policy"]["other"]["only_finish"] == 1
    assert result["unwitnessed"] == [dict(condition="ordinary", seed="3")]
