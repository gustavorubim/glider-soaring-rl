import sys
from pathlib import Path

import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.observed_wind import apply_sounding, catalogue
from soaring_rl.envs.wind_model import WindModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.prepare_soundings import components, process  # noqa: E402


def level(z, d, w):
    line = [" "] * 52
    line[16:21] = f"{z:5d}"
    line[40:45] = f"{d:5d}"
    line[46:51] = f"{w:5d}"
    return "".join(line)


def test_igra_components_and_quality_filters():
    assert components(90.0, 10.0) == pytest.approx((-10.0, 0.0))
    rows = [
        level(z, 359 if i % 2 else 1, 100)
        for i, z in enumerate((13, 500, 1000, 1500, 2000, 2500, 3200))
    ]
    uv, status = process(rows)
    assert status == "accepted" and all(v < -9.9 for _, v in uv)
    assert process([level(13, 10, 100), level(3050, 10, 100)])[1] == "gap_above_750m"
    assert process([level(500, 10, 100), level(3050, 10, 100)])[1] == "lowest_above_150m"


def test_soundings_do_not_mix_launch_dates_across_splits():
    heights, groups = catalogue()
    assert 1000 in heights
    assert [len(groups[k]) for k in ("train", "development", "transfer")] == [121, 29, 57]
    tr, dev, te = ({day for day, _ in groups[k]} for k in ("train", "development", "transfer"))
    assert max(tr) < min(dev) < max(dev) < min(te)
    for seed in range(10):
        wind = WindModel()
        day = apply_sounding(wind, "sonde_mix", seed, 360 + seed)
        assert day in tr


def test_mixed_sounding_resets_preserve_user_supplied_synthetic_wind():
    env = SoaringEnv(sky_profile="sonde_mix", wind_speed=2.5, thermal_density=0)
    seen = set()
    for seed in range(20):
        env.reset(seed=seed)
        measured = env.wind.measured_wind is not None
        seen.add(measured)
        assert env.wind_speed == 2.5
        assert ("sounding_day" in env.task_meta) == measured
        if not measured:
            assert env.wind.mean_speed == 2.5
    assert seen == {True, False}


def test_paired_log_and_measured_winds_share_the_scenario_and_one_km_vector():
    a, b = [
        SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile=p)
        for p in ("sonde_dev", "sonde_log_dev")
    ]
    for e in (a, b):
        e.reset(seed=7400001)
    assert a.wind.sounding_day == b.wind.sounding_day
    assert a.state.x == b.state.x and a.state.y == b.state.y and a.state.alt == b.state.alt
    assert a.glider.MASS == b.glider.MASS and a.task.total_distance == b.task.total_distance
    np.testing.assert_array_equal(a._wind_err, b._wind_err)
    np.testing.assert_array_equal(a.thermals._thermal_x, b.thermals._thermal_x)
    np.testing.assert_allclose(
        a.wind.get_wind_at_altitude(1000), b.wind.get_wind_at_altitude(1000), atol=1e-10
    )
    assert any(
        not np.allclose(a.wind.get_wind_at_altitude(h), b.wind.get_wind_at_altitude(h))
        for h in (150, 500, 1500, 2500)
    )
