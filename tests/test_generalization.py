import math

import numpy as np
import pytest

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv
from soaring_rl.envs.glider_dynamics import GliderDynamics, GliderState
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.pilot_memory import PilotMemory


def test_speed_cycling_dissipates_total_energy_in_still_air():
    g = GliderDynamics()
    g.energy_exchange = True
    state = GliderState(alt=1800, vy=24)
    for i in range(300):
        nxt = g.step(state, 0.4 if i % 80 < 40 else -0.4, 1 if i % 30 < 15 else -1)
        initial = state.alt + state.airspeed**2 / (2 * g.G)
        final = nxt.alt + nxt.airspeed**2 / (2 * g.G)
        assert initial - final == pytest.approx(
            g.get_sink_rate(nxt.airspeed, nxt.bank) * g.dt, abs=1e-8
        )
        assert final < initial
        state = nxt


def test_weather_clock_independent_of_pilot_altitude_and_actions():
    a, b = [
        SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile="changing") for _ in range(2)
    ]
    for e in (a, b):
        e.reset(seed=7100)
    strengths = a.thermals._thermal_strength.copy()
    b.state.alt -= 200
    for _ in range(40):
        a.step(np.array([0.6, 0.1]))
        b.step(np.array([-0.3, 0.8]))
    np.testing.assert_allclose(a._drift_off, b._drift_off)
    np.testing.assert_allclose(a.thermals._thermal_strength, b.thermals._thermal_strength)
    assert not np.allclose(a.thermals._thermal_strength, strengths)


def test_observations_read_instruments_and_history_clears_on_reset():
    base = SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile="changing")
    ego = EgocentricObservationWrapper(base, wind=True, cloud_map=True, wind_frame="course")
    e = PilotMemory(ego)
    obs, _ = e.reset(seed=99)
    original = obs.copy()
    obs, *_ = e.step(np.zeros(2))
    assert obs.shape == (71,) and obs[5] == pytest.approx(base.pilot_climb / 3)
    assert not math.isclose(base.pilot_climb, base.state.vz, abs_tol=1e-4)
    assert obs[4] == pytest.approx((base.pilot_altitude - base.min_altitude) / 1000)
    obs, _ = e.reset(seed=99)
    np.testing.assert_array_equal(original, obs)


def test_reflecting_twice_restores_all_stacked_instruments_and_cloud_cells():
    from soaring_rl.envs.reflection import permutation

    idx, sign = permutation(71, 4)
    obs = np.arange(284, dtype=np.float32)
    reflected = obs[idx] * sign
    np.testing.assert_array_equal(reflected[idx] * sign, obs)
    for i in range(4):
        off = 71 * i
        assert reflected[off + 69] == -obs[off + 69]
        np.testing.assert_array_equal(
            reflected[off + 14 : off + 63].reshape(7, 7),
            obs[off + 14 : off + 63].reshape(7, 7)[:, ::-1],
        )
        assert reflected[off + 4] == obs[off + 4]


def test_periodic_street_weather_preserves_task_and_sensor_uncertainty():
    envs = [
        SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile=p)
        for p in ("shifted", "streets")
    ]
    for e in envs:
        e.reset(seed=9121)
    a, b = envs
    assert a.task.total_distance == b.task.total_distance
    assert a.state.alt == b.state.alt and a.glider.MASS == b.glider.MASS
    np.testing.assert_array_equal(a.cues.s, b.cues.s)
    np.testing.assert_array_equal(a.cues.real, b.cues.real)
    np.testing.assert_array_equal(a._wind_err, b._wind_err)
    assert not np.array_equal(a.thermals._thermal_x, b.thermals._thermal_x)
    assert a._climb_lag == b._climb_lag and a._drift_height == b._drift_height
    f = b.thermals
    x, y = f._thermal_x[0], f._thermal_y[0]
    assert np.isfinite(f.mean_profile).all()
    width, height = f.period
    assert f.get_lift(x, y, 900) == pytest.approx(f.get_lift(x + width, y - height, 900), abs=1e-8)


def test_street_field_has_near_zero_plane_mean_including_sink_rings():
    from soaring_rl.envs.street_field import StreetField

    f = StreetField((0.0, 0.0, 6000.0, 6000.0), density=0.65, seed=2, radius_mean=175)
    f.organize(0.45, np.random.default_rng(3))
    coords = (np.arange(150) + 0.5) * 40
    vals = np.array([f.get_lift(x, y, 900.0) for x in coords for y in coords])
    assert abs(vals.mean()) < 0.012
    assert vals.min() < -0.1 and vals.max() > 0.5


def test_alternative_polar_matches_published_still_air_targets_at_assumed_reference_mass():
    g = GliderDynamics()
    g.MASS = 500.0
    g.use_headline_polar()
    min_speed = 0.65 * 34 * math.sqrt(3.0) / 2.0
    best_speed = min_speed * 3.0**0.25
    assert g.get_sink_rate(min_speed, 0.0) == pytest.approx(0.65)
    assert best_speed / g.get_sink_rate(best_speed, 0.0) == pytest.approx(34.0)
    a, b = [
        SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile=profile)
        for profile in ("shifted", "polar")
    ]
    for e in (a, b):
        e.reset(seed=840)
    assert a.glider.MASS == b.glider.MASS and a.state.alt == b.state.alt
    assert a.glider.CD0 != b.glider.CD0
    np.testing.assert_array_equal(a.cues.s, b.cues.s)
