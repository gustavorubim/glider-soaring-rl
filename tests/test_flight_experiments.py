"""Checks for the matched fine-tune and cockpit-only diagnostic controller."""

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from flight_assist import Assist
from flight_confirm import Combined
from flight_drills import measures
from flight_eval import CASES, PANELS
from flight_scores import GROUPS, aggregate, group
from flight_train import TrainingControl
from lift_tracker import LiftTracker, circle_command
from phase_bank import PhaseControl
from roll_study import launches


def test_matched_design():
    assert len(CASES) == len(set(CASES)) == 11
    assert [sum(group(*x) == label for x in CASES) for label in GROUPS] == [1, 1, 3, 3, 3]
    starts = [seed for base, levels in PANELS.values() for _, seed, _ in launches(base, 10, levels)]
    assert len(set(starts)) == 120


def test_resampling_counts_starts_once():
    rows = []
    for seed in range(5):
        for variant in GROUPS:
            for i in range(1 if variant in ("parent", "retrofit") else 3):
                rows.append(
                    dict(
                        panel="shifted",
                        family="wind",
                        seed=seed,
                        variant=variant,
                        finish=int(variant == "adaptive" and i == 0),
                        safe=0,
                        score_time=0.8,
                        roll_deg_rate=2,
                        fast_rate=4,
                        wide_rate=5,
                        low_s=10,
                        turn_fraction=0.2,
                    )
                )
    rows = aggregate("shifted", pd.DataFrame(rows))
    row = next(r for r in rows if r["variant"] == "adaptive" and r["reference"] == "parent")
    assert row["starts"] == 5
    assert row["finish_lo"] == pytest.approx(1 / 3) == row["finish_hi"]


def test_training_wrapper_applies_the_observed_response():
    class Base(gym.Env):
        def step(self, a):
            return a

    env = Base()
    env.state = SimpleNamespace(x=0, y=0, bank=0.0)
    env.task = SimpleNamespace(
        current_waypoint_idx=1, current_waypoint=SimpleNamespace(x=10000, y=0)
    )
    env.sensed_lift = env.pilot_climb = 0.0
    guide = SimpleNamespace(env=env, final_active=False)
    train = TrainingControl(guide, "adaptive")
    log = PhaseControl(guide, "adaptive")
    for wrapper in (train, log):
        wrapper.reset()
    for step in range(50):
        guide.final_active = step in (10, 11, 31)
        a = np.array([0.6 * (-1) ** step, 0.8], dtype=np.float32)
        actual = train.step(a)
        np.testing.assert_array_equal(actual, log.apply(a, guide.final_active))
        if step in (10, 11, 12, 31, 32):
            np.testing.assert_array_equal(a, actual)


def test_tracker_uses_only_recent_signals_and_releases():
    tracker = LiftTracker()
    base = np.array([0.0, 0.1])
    for i in range(80):
        assert tracker.command(0, 20 * i, 0, 0.18 * (-1) ** i, 0, 0, base) is base
    for i in range(6):
        out = tracker.command(0, 1600 + 20 * i, 0, 1.2, 0, 0, base)
    assert tracker.starts == 1 and np.all(abs(out) <= 1)
    for _ in range(20):
        out = tracker.command(0, 1720, 0, 0, 0, 0, base)
    assert tracker.target is None and out is base


def test_mirrored_orbits_and_finite_center():
    for dx, dy in [(20, 100), (20, 0), (0, 0)]:
        a = circle_command(dx, dy, 0.5, 1, 46)
        b = circle_command(-dx, dy, -0.5, -1, 46)
        assert np.all(abs(a) <= 1)
        np.testing.assert_allclose(a, b * [-1, 1])


def test_capture_requires_gain_and_turn_together():
    zeros = np.zeros(180)
    data = dict(alt=zeros + 850, heading=zeros, speed=zeros + 25, bank=zeros, guided=zeros, y=zeros)
    assert not measures(data, 800)["capture"]
    data["heading"] = np.arange(1, 181) * 0.2
    assert measures(data, 800)["capture"]
    data["alt"][:120] = 800
    assert not measures(data, 800)["capture"]


def test_assist_hands_back_to_guidance_and_limits_weak_climbs():
    pilot = Assist()
    base = np.array([0.0, 0.0])

    def act(alt=800, guided=False, distance=3000):
        return pilot.act(base, guided, 0, 0, 0, 1.2, 0, 0, alt, 20, distance)

    for _ in range(10):
        assert act(1000) is base
    for _ in range(10):
        act()
    assert pilot.elapsed > 0
    assert act(guided=True) is base
    assert pilot.elapsed == 0
    for _ in range(44):
        assert act() is base
    for _ in range(44):
        act()
    assert pilot.elapsed == 40
    assert act() is base
    for _ in range(60):
        act()
    assert pilot.elapsed > 0
    assert act(distance=600) is base


def test_hybrid_resets_bank_memory_across_tracking_and_guidance():
    env = gym.Env()
    env.state = SimpleNamespace(x=0, y=0, heading=0.0, bank=0.0, alt=800.0, airspeed=25.0)
    env.task = SimpleNamespace(
        current_waypoint_idx=1, current_waypoint=SimpleNamespace(x=0, y=35000)
    )
    env.sensed_wind = lambda alt: (0.0, 0.0)
    env.pilot_altitude = 800.0
    env.sensed_lift = env.pilot_climb = 0.0
    pilot = Combined(SimpleNamespace(env=env), "hybrid")
    pilot.reset()
    cmd = np.array([0.2, 0.0])
    pilot.apply(cmd, False)
    assert pilot.apply(-cmd, False)[0] == pytest.approx(0.0)
    env.sensed_lift = 1.2
    for _ in range(6):
        out = pilot.apply(cmd, False)
    assert out[1] == pytest.approx(-0.4) and pilot.response.last is None
    assert pilot.apply(cmd, True) is cmd
    assert not pilot.assist.elapsed and pilot.response.last is None
    np.testing.assert_array_equal(pilot.apply(-cmd, False), -cmd)
