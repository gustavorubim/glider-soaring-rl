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


def test_flight_intervals_separate_shared_finishes_from_all_launches():
    a = dict(
        condition="ordinary",
        seed=1,
        outcome="finished",
        seconds=1000,
        circle_s=180,
        score_time=0.5,
        low_s=0,
        safe=1,
    )
    b = dict(a, seconds=900, circle_s=120, score_time=0.45)
    results = paired_completion_uncertainty([a], [b])["flight_bootstrap_ci95"]
    assert results["shared_elapsed_ratio"] == pytest.approx([0.9, 0.9])
    assert results["shared_circling_delta_min"] == [-1, -1]
    assert results["all_launch_deadline_cost_delta"] == pytest.approx([-0.05, -0.05])
    results = paired_completion_uncertainty(
        [a], [dict(b, outcome="landed_out", score_time=1, safe=0)]
    )["flight_bootstrap_ci95"]
    assert results["shared_elapsed_ratio"] is None and results[
        "all_launch_deadline_cost_delta"
    ] == [0.5, 0.5]
    unsafe = dict(b, safe=0, low_s=15, score_time=0.2)
    results = paired_completion_uncertainty([a], [unsafe])["flight_bootstrap_ci95"]
    assert results["all_launch_deadline_cost_delta"] == pytest.approx([-0.3, -0.3])
    assert results["reserve_deadline_cost_delta"] == pytest.approx([0.5, 0.5])
