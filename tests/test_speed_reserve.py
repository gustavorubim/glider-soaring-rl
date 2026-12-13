"""Speed objectives, final-glide authority and paired flight scoring."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv
from soaring_rl.envs.speed_guidance import SpeedGuidance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from speed_eval import FlightMetrics  # noqa: E402
from speed_study import eligible, paired  # noqa: E402


def test_race_clock_charges_whole_failed_budget():
    e = SoaringEnv(
        race_clock=240,
        reserve_cost=0.20,
        reserve_margin=150,
        start_altitude=151,
        thermal_density=0,
        wind_speed=0,
        max_time=900,
    )
    e.reset(seed=9)
    for _ in range(20):
        _, _, done, truncated, info = e.step(np.zeros(2))
        if done or truncated:
            break
    assert done and info["altitude"] < e.min_altitude
    assert info["reward_terms"]["race_clock"] == pytest.approx(-240.0)
    assert info["reward_terms"]["reserve"] < 0


def test_clock_prices_time_on_success_and_zero_cost_above_reserve():
    e = SoaringEnv(race_clock=240, reserve_cost=0.20, thermal_density=0, wind_speed=0, max_time=100)
    e.reset(seed=4)
    e.task.started = True
    e.task.current_waypoint_idx = len(e.task.waypoints) - 1
    e.state.x, e.state.y = e.task.current_waypoint.x, e.task.current_waypoint.y
    _, _, done, _, info = e.step(np.zeros(2))
    assert done and info["task_finished"]
    assert info["reward_terms"]["race_clock"] == pytest.approx(-2.4)
    assert info["reward_terms"]["reserve"] == 0


def test_final_glide_speed_and_release_on_insufficient_height():
    e = SoaringEnv(wind_speed=0, wind_sensor="exact")
    w = SpeedGuidance(e, "final")
    w.reset(seed=42)
    action = np.array([0.6, -0.9], dtype=np.float32)
    assert w.action(action) is action
    e.task.started = True
    e.task.current_waypoint_idx = len(e.task.waypoints) - 1
    wp = e.task.current_waypoint
    e.state.x, e.state.y, e.state.heading = wp.x, wp.y - 7000, 0.0
    e.state.alt = 1200
    np.testing.assert_allclose(w.action(action), [0.0, 1.0], atol=1e-6)
    e.state.alt = 310
    assert w.action(action) is action and not w.final_active
    w.reset(seed=43)
    assert not w.cruise_active and not w.final_active


def test_cruise_hysteresis_and_crosswind_correction():
    e = SoaringEnv(wind_speed=0)
    w = SpeedGuidance(e, "cruise")
    w.reset(seed=9)
    e.task.started = True
    e.task.current_waypoint_idx = 1
    a = np.zeros(2)
    for h, active in [(1000, False), (1300, True), (950, True), (850, False)]:
        e.state.alt = h
        w.action(a)
        assert w.cruise_active == active
    east = SpeedGuidance.track_command(0, 0, 5, 30, 24)
    assert east[0] < 0 and east[1] == pytest.approx(0.6)


def test_sustained_turn_counts_both_sinking_and_climbing_seconds():
    m = FlightMetrics(SimpleNamespace(x=0.0, y=0.0, alt=1000.0, heading=0.0), 300.0)
    wp = SimpleNamespace(x=0.0, y=1000.0)
    for i in range(1, 31):
        m.step(dict(position=(0.0, i), heading=10 * i, bank_angle=35.0, altitude=1000.0), wp, 1.0)
    m.step(dict(position=(0.0, 31), heading=300.0, bank_angle=0.0, altitude=250.0), wp, 1.0)
    for i in range(1, 6):
        m.step(
            dict(position=(0.0, 31 + i), heading=300.0 - 10 * i, bank_angle=-30.0, altitude=400.0),
            wp,
            1.0,
        )
    m.end_turn()
    assert m.circle_s == 30 and m.low_s == 1 and m.min_alt == 250


def test_selection_rejects_speed_bought_with_failures_or_low_flights():
    base = dict(
        common=8,
        finished=8,
        landouts=1,
        safe_finishes=7,
        low_flights=2,
        low_time_pct=1.0,
        scored_time=0.65,
    )
    fast = dict(base, time_saved_pct=5.0, circle_minutes=-2.0, scored_time=0.60)
    assert eligible(base, fast)
    assert not eligible(base, dict(fast, finished=7))
    assert not eligible(base, dict(fast, low_flights=3))
    with pytest.raises(ValueError, match="Scenarios differ"):
        r = dict(
            bucket="boss",
            seed=1,
            task_km=55.0,
            wind=0.0,
            density=2.0,
            radius=150.0,
            shape="triangle",
            limit_s=7200,
        )
        paired([r], [dict(r, wind=1.0)])


def test_route_guidance_budgets_the_leg_after_the_current_turnpoint():
    e = SoaringEnv(task_distance_km=10, wind_speed=0, wind_sensor="exact")
    w = SpeedGuidance(e, "route")
    w.reset(seed=8)
    e.task.started = True
    e.task.current_waypoint_idx = len(e.task.waypoints) - 2
    wp = e.task.current_waypoint
    e.state.x, e.state.y = wp.x, wp.y - 1200
    a = np.array([-0.75, -0.9], np.float32)
    e.state.alt = 520
    assert w.action(a) is a  # next turn is close, but the home leg needs lift
    e.state.alt = 1900
    assert w.action(a)[1] > 0


def test_higher_reserve_delays_a_direct_glide():
    e = SoaringEnv(wind_speed=0)
    normal = SpeedGuidance(e, "final", 150)
    higher = SpeedGuidance(e, "final", 350)
    normal.reset(seed=12)
    higher.reset(seed=12)
    e.task.started = True
    e.task.current_waypoint_idx = len(e.task.waypoints) - 1
    wp = e.task.current_waypoint
    e.state.x, e.state.y, e.state.alt = wp.x, wp.y - wp.radius - 2000, 620
    action = np.array([-0.6, -0.8])
    assert normal.action(action) is not action
    assert higher.action(action) is action
