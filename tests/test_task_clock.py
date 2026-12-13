import sys
from pathlib import Path

import numpy as np
import pytest

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.task_clock import TaskClock  # noqa: E402


def test_shorter_clock_is_visible_and_expires_as_a_real_terminal_failure():
    raw = SoaringEnv(max_time=50, thermal_density=0, wind_speed=0)
    e = TaskClock(EgocentricObservationWrapper(raw), 0.6, randomize=False)
    for _ in range(2):
        obs, _ = e.reset(seed=43)
        assert raw.max_time == 30 and obs[10] == pytest.approx(0.6)
        for i in range(30):
            obs, _, term, trunc, info = e.step(np.zeros(2, dtype=np.float32))
            assert term == (i == 29) and not trunc
        assert info["outcome"] == "timeout" and obs[10] == 0


def test_training_clocks_reuse_the_physical_task_and_weather_sequence():
    def make():
        return EgocentricObservationWrapper(
            SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile="changing"),
            cloud_map=True,
        )

    a = make()
    b = TaskClock(make(), 0.7, randomize=True)
    scales = []
    for seed in range(10):
        x, _ = a.reset(seed=seed)
        y, _ = b.reset(seed=seed)
        assert b.nominal == a.unwrapped.max_time
        assert y[10] == pytest.approx(b.scale)
        np.testing.assert_array_equal(np.delete(x, 10), np.delete(y, 10))
        np.testing.assert_array_equal(
            a.unwrapped.thermals._thermal_x, b.unwrapped.thermals._thermal_x
        )
        scales.append(b.scale)
    assert any(v == 1 for v in scales) and any(0.7 <= v < 1 for v in scales)
