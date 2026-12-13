import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.whole_flight import advantages  # noqa: E402


def test_full_flight_baseline_treats_failed_flights_identically_and_uses_other_members():
    np.testing.assert_array_equal(advantages([-1, -1, -1]), [0, 0, 0])
    np.testing.assert_allclose(advantages([1.25, -1, -1]), [2.25, -1.125, -1.125])
    assert advantages([1.4, 1.35, 1.3]).sum() == pytest.approx(0)
    with pytest.raises(ValueError):
        advantages([1])
