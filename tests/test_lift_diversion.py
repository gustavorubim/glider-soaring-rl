import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.diversion import LiftDiversion  # noqa: E402


def frame():
    f = np.zeros(71, np.float32)
    f[1] = 1
    f[4] = 0.7
    f[11] = 1
    f[7] = -0.2
    return f


def test_empty_observation_does_not_create_a_target_and_low_height_limits_reach():
    pilot = LiftDiversion()
    f = frame()
    a = np.array([-0.2, -0.3], np.float32)
    for _ in range(30):
        assert pilot.action(a, f) is a
    f[14 + 3 * 7 + 4] = 0.8
    assert pilot.choose(f)[0] is not None
    f[4] = 0.21
    assert pilot.choose(f)[0] is None


def test_reflecting_observed_cue_flips_turn_and_lift_releases_control():
    f = frame()
    g = frame()
    f[14 + 3 * 7 + 4] = 0.8
    g[14 + 3 * 7 + 2] = 0.8
    a = np.array([0.0, 0.0], np.float32)
    left = LiftDiversion()
    right = LiftDiversion()
    for _ in range(21):
        x = left.action(a, g)
        y = right.action(a, f)
    assert left.dest and right.dest and x[0] < 0 < y[0]
    f[6] = 0.50
    assert right.action(a, f) is a and not right.dest
