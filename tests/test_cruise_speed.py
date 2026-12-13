import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.cruise_speed import CruiseSpeed  # noqa: E402


def test_speed_to_fly_accounts_for_wind_sink_and_expected_climb():
    c = CruiseSpeed("maccready_speed")
    still = c.best_speed(0, 0, 0, 0)
    assert c.best_speed(-8, 0, 0, 0) >= still
    assert c.best_speed(0, 0, -1.5, 1.5) > still
    assert c.best_speed(0, 80, 0, 0) is None


def test_cruise_teacher_changes_only_pitch_in_a_settled_cruise():
    c = CruiseSpeed("maccready_speed")
    base = np.array([0.1, -0.8], np.float32)
    frame = np.zeros(71, np.float32)
    frame[1] = frame[4] = frame[11] = 1
    action = c.action(base, frame)
    assert action[0] == base[0] and action[1] > base[1]
    frame[4] = 0.25
    np.testing.assert_array_equal(c.action(base, frame), base)
    frame[4] = 1
    frame[8] = 0.60
    np.testing.assert_array_equal(c.action(base, frame), base)
