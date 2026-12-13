import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.uncertainty import paired_completion_uncertainty  # noqa: E402


def test_duplicated_weather_twins_do_not_double_independent_evidence():
    refs = [
        dict(condition=c, seed=s, outcome="landed_out")
        for s in range(5)
        for c in ("measured", "log")
    ]
    ours = [dict(v, outcome="finished") for v in refs]
    d = paired_completion_uncertainty(refs, ours)
    assert d["paired_sign_p"] == pytest.approx(2 / 32)
    assert d["independent_seeds"] == 5 and d["paired_launches"] == 10
    assert d["paired_bootstrap_ci95_pp"] == [100.0, 100.0]
    assert paired_completion_uncertainty(refs, refs)["paired_sign_p"] == 1


def test_opposite_weather_effects_cancel_inside_each_matched_course():
    left = [
        dict(condition=c, seed=s, outcome="finished" if c == "log" else "landed_out")
        for s in range(8)
        for c in ("measured", "log")
    ]
    right = [
        dict(v, outcome="finished" if v["condition"] == "measured" else "landed_out") for v in left
    ]
    d = paired_completion_uncertainty(left, right)
    assert d["paired_sign_p"] == 1 and d["paired_bootstrap_ci95_pp"] == [0.0, 0.0]
