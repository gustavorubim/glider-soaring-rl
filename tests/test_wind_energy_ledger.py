import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/overnight"))
from energy_sources import shear_height  # noqa: E402


def test_horizontal_wind_account_changes_sign_and_closes_return_to_initial_wind():
    vx, vy = 24.0, 3.0
    wa = (2.0, 1.0)
    wb = (4.0, -0.5)
    g = 9.81
    expected = ((vx - wb[0]) ** 2 + (vy - wb[1]) ** 2 - (vx - wa[0]) ** 2 - (vy - wa[1]) ** 2) / (
        2 * g
    )
    assert shear_height(vx, vy, *wa, *wb, g) == pytest.approx(expected)
    assert shear_height(vx, vy, *wb, *wa, g) == pytest.approx(-expected)
    assert shear_height(vx, vy, *wa, *wa, g) == 0
