"""Control timing, handoffs and independent motion checks for the paired screen."""

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from roll_analysis import spans, turning_seconds  # noqa: E402
from roll_study import Control, launches  # noqa: E402


@pytest.mark.parametrize(
    "arm,banks,speeds",
    [
        ("original", [1, -1, 1], [1, -1, 0]),
        ("filter", [1, 0, 0.5], [1, -1, 0]),
        ("hold", [1, 1, 1], [1, 1, 0]),
    ],
)
def test_commands_and_handoff(arm, banks, speeds):
    ctrl = Control(SimpleNamespace(env=gym.Env()), arm)
    ctrl.reset(seed=0)
    raw = np.array([[1, 1], [-1, -1], [1, 0]], np.float32)
    before = raw.copy()
    actual = np.array([ctrl.apply(cmd, False) for cmd in raw])
    np.testing.assert_array_equal(actual.T, [banks, speeds])
    np.testing.assert_array_equal(before, raw)
    assert ctrl.previous is not None
    guided = np.array([0.2, 0.8])
    assert ctrl.apply(guided, True) is guided
    assert ctrl.previous is None
    np.testing.assert_array_equal(ctrl.apply(raw[1], False), raw[1])
    ctrl.reset()
    np.testing.assert_array_equal(ctrl.apply(raw[0], False), raw[0])


def test_geometry_and_start_balance():
    jobs = launches()
    assert jobs == launches() and len({s for _, s, _ in jobs}) == 120
    for family in {f for f, _, _ in jobs}:
        ns = [n for f, _, n in jobs if family == f]
        assert len(ns) == 20 and sorted(ns.count(n) for n in set(ns)) == [6, 7, 7]


def test_runs_include_terminal_second_and_splits():
    assert list(spans(np.array([0, 1, 1, -1, -1, 0, 1]))) == [
        (0, 1),
        (1, 3),
        (3, 5),
        (5, 6),
        (6, 7),
    ]


def test_heading_check_overlaps_and_opposing_turns():
    assert turning_seconds(np.full(40, np.deg2rad(12)), 25) == 40
    assert turning_seconds(np.full(10, np.deg2rad(12)), 25) == 0
    assert turning_seconds(np.tile(np.deg2rad([12, -12]), 30), 25) == 0
    assert turning_seconds(np.r_[np.zeros(25), np.full(25, np.deg2rad(-11))], 25) == 25
