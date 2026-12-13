import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.orbit_departure import OrbitDeparture  # noqa: E402


def frames(gain_per_s=0.0, cue=True, height=0.85, count=80):
    for i in range(count):
        f = np.zeros(71, np.float32)
        f[1] = 1
        f[4] = height + gain_per_s * i / 1000
        f[8] = 0.52
        f[9] = 0.8
        f[11] = 1
        if cue:
            f[14 + 3 * 7 + 3] = 0.8
        yield f


def test_departure_requires_a_complete_weak_turn_and_an_affordable_cue():
    base = np.array([0.52, -0.1], np.float32)
    weak = OrbitDeparture(2)
    actions = [weak.action(base, f) for f in frames()]
    assert all(np.array_equal(a, base) for a in actions[:50])
    assert weak.exits == 1 and any(not np.array_equal(a, base) for a in actions[50:])
    for kwargs in (dict(cue=False), dict(gain_per_s=1.1), dict(height=0.45)):
        c = OrbitDeparture(1)
        assert all(np.array_equal(c.action(base, f), base) for f in frames(**kwargs))
        assert c.exits == 0
