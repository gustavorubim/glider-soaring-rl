"""Causal sensor, hysteresis, safety of handoffs and paired estimation tests."""

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from phase_analysis import compare, reconstruct  # noqa: E402
from phase_bank import BankResponse, PhaseControl  # noqa: E402
from phase_study import protocol  # noqa: E402


def test_phase_order_and_memory():
    b = BankResponse()
    assert b.target(4, 0, 0, 0, 3000, 1) == 4
    assert b.target(-4, 4, 0, 0, 3000, 1) == 0
    assert b.mode == "glide"
    b.target(5, 0, 1, 0, 3000, 1)
    assert b.mode == "search"
    b.target(32, 4, 2, 1, 3000, 1)
    assert (b.mode, b.weight) == ("entry", 0.9)
    b.target(36, 27, 0, 0, 3000, 1)
    assert (b.mode, b.weight) == ("center", 0.7)
    b.target(0, 26, 0, 0, 3000, 1)
    assert (b.mode, b.weight) == ("exit", 0.88)
    for _ in range(12):
        b.target(0, 0, 0, 0, 3000, 1)
    assert b.mode == "glide"
    b.target(0, 0, 0, 0, 800, 1)
    assert b.mode == "waypoint"
    for _ in range(6):
        b.target(0, 0, 0, 0, 3000, 2)
    assert b.mode == "waypoint"
    b.target(0, 0, 0, 0, 3000, 2)
    assert b.mode == "glide"


def test_mirrored_banks_and_no_overshoot():
    a, b = BankResponse(), BankResponse()
    rng = np.random.default_rng(42)
    for _ in range(500):
        x, bank = rng.uniform(-60, 60, 2)
        sensor = (*rng.normal(size=2), rng.uniform(500, 8000), 2)
        prev = a.last or 0
        out = a.target(x, bank, *sensor)
        assert out == pytest.approx(-b.target(-x, -bank, *sensor))
        assert min(prev, x) <= out <= max(prev, x)
        assert a.mode == b.mode


@pytest.mark.parametrize("arm", ["adaptive", "light", "original", "filter"])
def test_guidance_override_and_episode_reset(arm):
    env = gym.Env()
    env.state = SimpleNamespace(x=0, y=0, bank=0.0)
    env.task = SimpleNamespace(
        current_waypoint=SimpleNamespace(x=0, y=3000), current_waypoint_idx=1
    )
    env.pilot_climb = env.sensed_lift = 0.0
    ctrl = PhaseControl(SimpleNamespace(env=env), arm)
    ctrl.reset(seed=2)
    cmd = np.array([0.6, 0.3], np.float32)
    ctrl.apply(cmd, False)
    second = ctrl.apply(-cmd, False)
    assert second[1] == -cmd[1]
    assert second[0] == pytest.approx(
        {"adaptive": 0, "filter": 0, "light": -0.3, "original": -0.6}[arm]
    )
    assert ctrl.apply(cmd, True) is cmd
    np.testing.assert_array_equal(ctrl.apply(-cmd, False), -cmd)
    ctrl.reset()
    np.testing.assert_array_equal(ctrl.apply(cmd, False), cmd)


def test_replay_catches_corrupt_targets():
    s = dict(
        requested_bank=[10, 0, 10, 5],
        bank=[10, 5, 1, 5],
        guided=[0, 0, 1, 0],
        bank_target=[10, 5, 1, 5],
        netto=[0] * 4,
        indicated_climb=[0] * 4,
        waypoint_distance=[2000] * 4,
        waypoint=[1] * 4,
    )
    assert list(reconstruct(s, [0] * 6)) == ["glide", "glide", "guidance", "glide"]
    s["bank_target"][1] = 3
    with pytest.raises(AssertionError):
        reconstruct(s, [0] * 6)


def test_disjoint_cases():
    panels = protocol()["panels"]
    assert [len(x["starts"]) for x in panels.values()] == [120, 60, 60]
    assert len({seed for p in panels.values() for _, seed, _ in p["starts"]}) == 240


def test_paired_comparison_requires_fingerprints():
    f = pd.DataFrame(dict(family=["a", "b"], panel=["x"] * 2, seed=[1, 2], fingerprint=["x", "y"]))
    with pytest.raises(AssertionError):
        compare(f, f.assign(fingerprint="bad"), "x", "agent", "a", "b")
