import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.clearance_exposure import low_intervals, paired_profile, profile  # noqa: E402


def test_low_intervals_count_each_sample_interval_once():
    assert low_intervals([0, 1, 2, 3, 4, 5], [310, 299, 298, 300, 299, 299]) == [
        (0.0, 2.0),
        (3.0, 5.0),
    ]


def test_rescues_and_shared_breaches_remain_distinct():
    x = dict(
        condition="ordinary",
        seed="1",
        fingerprint="a",
        outcome="finished",
        safe="1",
        low_s="0",
        min_alt="400",
    )
    y = dict(
        x, seed="2", fingerprint="b", outcome="landed_out", safe="0", low_s="100", min_alt="149"
    )
    b = [
        dict(x, safe="0", low_s="450", min_alt="175"),
        dict(y, outcome="finished", low_s="15", min_alt="260"),
    ]
    d = paired_profile([x, y], b)
    assert d["shared"] == 1 and d["new_breaches"] == 1 and d["rescued_after_breach"] == 1
    assert profile(b)["finishes_over_five_minutes_low"] == 1
    with pytest.raises(ValueError):
        paired_profile([x, y], [b[0], dict(b[1], fingerprint="other")])
