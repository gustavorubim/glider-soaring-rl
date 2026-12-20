"""Fixed cockpit histories must produce the same commands near navigation thresholds."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_world import STILL, lone, weather  # noqa: E402

from soaring_rl.world import fleet  # noqa: E402
from soaring_rl.world import flight as f  # noqa: E402

S, Q = f.S, f.Q


def replay(monkeypatch, *, guard=False, gps=0.0, target=500.0):
    w, _ = weather()
    s, p, sky = lone()
    p[Q["n_wp"]] = 2
    s[S["gx"]] = gps
    if guard:
        # 1% map slope about 100 m at the common GPS coordinate.
        w[:, :, :, f.ELEV, :, :12] = 70
        w[:, :, :, f.ELEV, :, 12:] = 130
        p[Q["field_prob"]], p[Q["field_seed"]], p[Q["margin"]] = 0.45, 7, 800
        s[S["agl_gnd"]] = 100
        best = np.zeros((3, 4))
        f.fields(s, p, best)
        # Stay 3 mm above the GPS threshold to avoid a numerical tie.
        agl = f.FLOOR + (best[0, 2] + p[Q["margin"]] - 1400) / 18 + 0.003
        assert 201 < agl < 599, agl
        s[S["h"]] = s[S["gh"]] = agl + 100
        target = 12000
    states = np.stack([s, s])
    states[:, S["x"]] = [-1.0, 1.0]
    captures = [[], []]

    def hold_measurements(s, p, sky, vol, meta, climbs, rng, i, cmd):
        captures[i].append(cmd.copy())
        s[S["t"]] += 1

    monkeypatch.setattr(f, "second", hold_measurements)
    f.advance.py_func(
        states,
        np.stack([p, p]),
        np.stack([sky, sky]),
        w,
        *STILL,
        np.zeros((2, f.CLIMBS, f.NC)),
        np.array([[target, 0.0]] * 2),
        np.array([[0.0, 12000.0]] * 2),
        np.array([[0.0, 2.0, 0.0, 0.0, 0.0]] * 2),
        np.full(2, f.CRUISE),
        np.array(list(fleet.REWARD.values())),
        np.zeros(2),
        np.ones(2, dtype=np.uint64),
        2,
        np.zeros((2, 0, 4)),
    )
    return states, np.array(captures)


def test_leg_does_not_steer_on_true_position(monkeypatch):
    states, commands = replay(monkeypatch)
    np.testing.assert_array_equal(commands[0, 0], commands[1, 0])
    np.testing.assert_array_equal(commands[0, 1], commands[1, 1])
    np.testing.assert_array_equal(states[:, S["idx"]], [0, 0])


def test_field_guard_uses_gps_on_a_slope(monkeypatch):
    states, commands = replay(monkeypatch, guard=True)
    np.testing.assert_array_equal(commands[0, 0], commands[1, 0])
    np.testing.assert_array_equal(states[:, S["mode"]], [f.CRUISE, f.CRUISE])
    np.testing.assert_allclose(states[:, S["agl_gnd"]], 100.0, atol=1e-8)


@pytest.mark.parametrize("gps,expected", [(-1, 0), (1, 1)])
def test_cylinder_scoring_and_display_are_separate(monkeypatch, gps, expected):
    states, _ = replay(monkeypatch, gps=gps)
    np.testing.assert_array_equal(states[:, S["idx"]], [expected, expected])
    np.testing.assert_array_equal(states[:, S["score_idx"]], [0, 1])


def test_compiled_scorer_and_slot_reset(monkeypatch):
    # Same physical and displayed positions, earlier fixes disagree about a turnpoint.
    # Only the aircraft whose physical track rounded it can actually finish.
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})
    a = fleet.Fleet(2, seed=5, reward=dict(fleet.REWARD))
    a.pr[:, Q["n_wp"]] = 2
    a.pr[:, Q["margin"]] = 0
    a.wx[:, :2] = [10000.0, 0.0]
    a.wy[:, :2] = 0
    for k in ("x", "y", "gx", "gy"):
        a.st[:, S[k]] = 0
    a.st[:, S["idx"]] = [0, 1]
    a.st[:, S["score_idx"]] = [1, 0]
    a.step(np.full(2, f.CRUISE), np.zeros((2, 5)))
    np.testing.assert_array_equal(a.st[:, S["outcome"]], [f.FINISHED, f.FLYING])
    assert a.progress(0) == a.pr[0, Q["km"]]
    assert a.progress(1) <= a.pr[1, Q["km"]] - 19
    a.renew([0, 1])
    for key in ("idx", "score_idx"):
        np.testing.assert_array_equal(a.st[:, S[key]], [0, 0])
