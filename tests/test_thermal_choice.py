import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.clearance_teacher import cruise_fraction  # noqa: E402
from overnight.thermal_choice import ClimbDecision, qualifies  # noqa: E402


def test_cruise_weight_moves_continuously_from_recovery_to_fast():
    assert [cruise_fraction(x) for x in (-1, 450, 650, 850, 3000)] == [0, 0, 0.5, 1, 1]
    assert np.all(np.diff([cruise_fraction(h) for h in range(300, 1000)]) >= 0)


def test_thermal_fork_needs_a_sustained_turn_and_reserve():
    f = np.zeros(71, dtype=np.float32)
    f[1], f[4], f[8], f[9], f[11], f[-7] = 1, 0.6, 0.5, 0.5, 1, 0.4
    c = ClimbDecision()
    for _ in range(24):
        assert not c.point(f)
    assert c.point(f)
    f[8], f[9] = -0.5, -0.5
    assert not c.point(f)
    f[4] = 0.43
    assert not any(c.point(f) for _ in range(40))
    f[13] = 0.3
    assert c.command("depart", f, np.zeros(2))[0] < 0
    assert c.command("stay", f, np.zeros(2))[0] < 0
    assert math.isfinite(c.command("depart", f, np.zeros(2))[1])


def test_thermal_lesson_needs_a_real_finish_and_preserves_reserve():
    parent = dict(outcome="finished", safe=1, low_s=0, seconds=1000)
    assert qualifies(parent, dict(parent, seconds=975))
    assert not qualifies(parent, dict(parent, seconds=990))
    assert not qualifies(parent, dict(parent, safe=0, low_s=1, seconds=900))
    assert not qualifies(parent, dict(parent, outcome="landed_out", seconds=100))
