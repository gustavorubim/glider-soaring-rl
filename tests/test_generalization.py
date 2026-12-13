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
