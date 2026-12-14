"""Independent EKF, uncertainty and optimizer checks."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from cockpit import Fix, Packet, polar
from cockpit_uncertainty import ADVANCED, Advanced, WindEKF, plan
from pilot_inputs import Navigation


def test_velocity_observation_converges_in_turns():
    k = WindEKF()
    for t in range(600):
        k.predict()
        theta = t * 0.25
        k.update(t, 3 + 24 * math.sin(theta), -2 + 24 * math.cos(theta), 24.48, (1, -1))
        assert np.linalg.eigvalsh(k.p).min() > 0
    np.testing.assert_allclose((k.e, k.n, k.scale), (3, -2, 1.02), atol=0.08)
    assert k.ready(600)
    assert not k.ready(602)
    x = k.e, k.n, k.scale
    k.update(599, -8, 0, 20)
    k.update(600, 15, 25, 72)
    assert (k.e, k.n, k.scale) == x
    (u, v), p = k.components(math.pi / 2)
    assert u == pytest.approx(k.e) and v == pytest.approx(-k.n)
    assert p[0, 0] == pytest.approx(k.p[0, 0])


def test_risk_sensitive_speed_limits():
    def solve(wind, height):
        return plan(polar(), wind, np.eye(2), 1.0, 0.75, 15000, height, 24.0)

    fast = solve((0, 0), 3000)
    low = solve((0, 0), 350)
    assert 20 <= low[0] < fast[0] <= 34 and fast[1] == 0 and low[1] == 1
    assert fast[2] > 0 and low[3] > 0
    assert solve((-35, 0), 800) is None
    assert solve((0, 36), 800) is None


def test_advanced_channels_are_causal_and_masked():
    nav = Navigation(0.0, 11000.0, 11000.0, 11000.0, True, 3000, 150, (), 500)
    a, b = Advanced(False), Advanced(True)
    for i in range(16):
        event = Fix(
            i,
            nav,
            tuple(
                Packet(k, i, i, v)
                for k, v in (
                    ("gps", (0, 0, 0, 24)),
                    ("air", (600, 24, 0, 0, 0)),
                    ("wind", (0, 0)),
                    ("vario", (1.0, 1.5)),
                    ("setting", (2, 0, 1.0, 0)),
                )
            ),
        )
        x, y = a.observe(event), b.observe(event)
        np.testing.assert_array_equal(x[:-6], y[:-6])
        assert np.isfinite(y).all() and len(y) == len(ADVANCED)
        assert x[-6] == 0 and y[-6] == int(i >= 7)
    fallback = b.observe(Fix(16, nav, (Packet("setting", 16, 16, None),)))
    assert fallback[-6] == 0 and b.display["robust"] is None
    b.reset()
    assert b.filter.fixes == 0 and b.advice is None
