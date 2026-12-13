import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/overnight"))
from orbit_diagnostic import translated_lift  # noqa: E402


def test_translation_preserves_turn_shape_and_includes_observed_path():
    ang = np.arange(16) * 2 * np.pi / 16
    points = np.column_stack((np.cos(ang), np.sin(ang))) + [2, 0]

    def field(x, y):
        return 10 - (x * x + y * y)

    actual, best = translated_lift(points, [np.array([0, 0])], field)
    assert actual == pytest.approx(5) and best == pytest.approx(9)
    assert translated_lift(points, [], field) == pytest.approx([5, 5])
