"""Direction and memory of the simulated total energy variometer."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tests")]
from test_world import STILL, lone  # noqa: E402
from world_thermal_probe import instrument  # noqa: E402

from soaring_rl.world import flight as f  # noqa: E402
from soaring_rl.world.gliders import density  # noqa: E402


@pytest.mark.parametrize("lag", (1, 2, 3))
def test_same_headwind_step_in_every_direction(lag):
    for deg in range(0, 360, 15):
        baseline = instrument(deg, lag, 0)
        for headwind in (-1, 1):
            response = instrument(deg, lag, headwind) - baseline
            assert response == pytest.approx(15 * headwind / (f.G * (1 + lag)), abs=1e-9)


def test_gust_projection_uses_change_and_mid_turn_heading():
    def sample(u, v, prev_u, prev_v, bank):
        s, p, sky = lone()
        s[f.S_GU], s[f.S_GV] = u / 0.85, v / 0.85
        s[f.S_GU0], s[f.S_GV0] = prev_u, prev_v
        s[f.S_PHI] = bank
        s[f.S_V] = 35
        p[f.P_ROUGH] = p[f.P_LAG] = p[f.P_TE_NOISE] = 0
        cmd = np.array([bank, 35 * math.sqrt(density(s[f.S_H]) / 1.225)])
        f.second(s, p, sky, *STILL, np.zeros((f.CLIMBS, f.NC)), np.array([1234], np.uint64), 0, cmd)
        assert (s[f.S_GU0], s[f.S_GV0]) == pytest.approx((u, v))
        return s[f.S_TE]

    reference = sample(0, 0, 0, 0, 0)
    assert sample(3, 0, 0, 0, 0) == pytest.approx(reference)
    assert sample(2, -2, 2, -2, 0) == pytest.approx(reference)
    bank = 0.45
    mid = f.G * math.tan(bank) / (2 * 35)
    response = sample(1, -2, 0, 0, bank) - sample(0, 0, 0, 0, bank)
    assert response == pytest.approx((2 * math.cos(mid) - math.sin(mid)) * 17.5 / f.G)
