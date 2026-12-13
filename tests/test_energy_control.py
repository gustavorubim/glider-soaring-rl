"""Tests of cockpit-only budget, fade detection and matched outcome measures."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from energy_control import Release, glide_cost, schedule, select_cue
from energy_drills import metrics
from energy_scores import return_count

POLAR = [(34, 1.25), (28, 0.88), (24, 0.67)]


def test_wind_cost_and_unreachable_leg():
    def cost(a, c):
        return glide_cost(6000, a, c, 24, 0.67)

    assert cost(5, 0) < cost(0, 0) < cost(-5, 0)
    assert cost(0, 6) == cost(0, -6) > cost(0, 0)
    assert math.isinf(cost(0, 26)) and math.isinf(cost(-26, 0))
    assert schedule([(8000, 0, 0), (10000, -40, 0)], POLAR, 2000)[1] == 0


def test_multi_leg_budget_and_hysteresis():
    legs = [(10000, 0, 0)]
    assert schedule(legs, POLAR, 1000)[1] == 34
    assert schedule(legs * 2, POLAR, 1000)[1] == 0
    assert schedule(legs, POLAR, 720)[1] == 0
    assert schedule(legs, POLAR, 720, holding=True)[1] == 24
    assert schedule(legs, POLAR, 740)[1] == 24


def test_energy_exchange_does_not_count_as_climbing():
    state = Release()
    for i in range(30):
        v = 34 - i * 0.4
        turning = state.update(1200 - v**2 / 19.62, v, (i * 0.3) % (2 * math.pi))
    assert turning and state.rate == pytest.approx(0.0, abs=1e-8)


def test_leave_requires_turn_energy_and_forward_options():
    state = Release()
    for i in range(51):
        turning = state.update(1100 + min(i, 25), 24, -0.28 * i)
        if i == 25:
            assert turning and not state.leave(1125, 100)
    assert turning and state.leave(1125, 100)
    assert not state.leave(940, 100)
    assert not state.leave(1125, -20)
    for _ in range(27):
        turning = state.update(1125, 24, 0.0)
    assert not turning


def test_cloud_score_uses_forward_visible_cues_only():
    grid = np.zeros(49)
    assert select_cue(grid, 0, 0, 20000, (0, 0), 0.7, 1250) is None
    grid[3] = 1
    assert select_cue(grid, 0, 0, 20000, (0, 0), 0.7, 1250) is None
    grid[3 * 7 + 3] = 0.95
    assert select_cue(grid, 0, 0, 20000, (0, 0), 0.7, 1250) == pytest.approx((0, 3000))
    assert select_cue(grid, 0, 0, 20000, (0, 0), 0.7, 640) is None


def test_returns_are_wind_corrected():
    s = dict(x=np.arange(1, 201) * 9.0, y=np.zeros(200), wx=np.full(200, 9.0), wy=np.zeros(200))
    events = [dict(start=0, end=20), dict(start=100, end=120)]
    assert return_count(s, events) == 1
    s["wx"] *= 0
    assert return_count(s, events) == 0


def test_planner_telemetry_survives_auto_reset():
    from types import SimpleNamespace

    import roll_study as study
    from energy_control import Planner
    from flight_train import guides

    _, cfg, mode = study.policy("completion")
    args = SimpleNamespace(
        **dict(cfg, level="night:ordinary", sky_profile="changing", speed_guidance=mode)
    )
    vec = study.run.make_vec(args, 1, None)
    guide = next(guides(vec))
    pilot = Planner(guide, "route")
    guide.env = pilot
    try:
        vec.seed(99110000)
        vec.reset()
        guide.unwrapped.max_time = 3.0
        pilot.raw = np.array([0.0, 0.0], dtype=np.float32)
        for _ in range(4):
            _, _, done, _ = vec.step(pilot.raw[None, :])
            if done[0]:
                break
        assert done[0] and not pilot.log
        assert len(pilot.trace) == len(pilot.auxiliary["planning"]) > 0
    finally:
        vec.close()
        guide.env = pilot.env


def test_decision_drill_rejects_passes_and_detects_exits():
    a = np.zeros(360)
    s = dict(heading=a.copy(), alt=a + 1100, speed=a + 25, y=a, bank=a, guided=a)
    assert not metrics(s, 1000)["exit_after_capture"]
    s["heading"][:40] = 0.25 * np.arange(1, 41)
    r = metrics(s, 1000)
    assert r["capture"] and r["exit_after_capture"] and r["exit_s"] == 40
