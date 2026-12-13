"""Flight-envelope and finite-horizon regressions for saved glider policies."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv
from soaring_rl.envs.glider_dynamics import GliderDynamics, GliderState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import run  # noqa: E402
from eval_model import evaluation_args  # noqa: E402


@pytest.mark.parametrize('speed,angle', [(20, 60), (20, -60), (30, 60), (24, 20)])
def test_coordinated_turn_respects_lift_and_polar(speed, angle):
    g = GliderDynamics()
    bank = math.radians(angle)
    st = GliderState(vy=speed, bank=bank)
    nxt = g.step(st, bank/g.MAX_BANK, (speed-g.V_BEST_LD)/10)
    max_load = 0.5 * g.RHO * speed**2 * g.WING_AREA * g.CL_MAX / (g.MASS*g.G)
    expected = math.copysign(min(abs(bank), math.acos(1/max_load)), angle)
    load = 1/math.cos(nxt.bank)
    assert load <= max_load + 1e-12
    assert nxt.bank == pytest.approx(expected)
    assert nxt.yaw_rate == pytest.approx(g.G*math.tan(expected)/speed)
    assert g.get_turn_rate(speed, bank) == pytest.approx(nxt.yaw_rate)
    assert nxt.vz == pytest.approx(-g.get_sink_rate(speed, bank))
    assert nxt.airspeed == pytest.approx(speed)


def test_ego_airspeed_under_headwind_and_tailwind():
    readings = []
    for wind in (-8, 8):
        e = EgocentricObservationWrapper(SoaringEnv(wind_speed=4))
        obs, _ = e.reset(seed=92)
        assert obs[7] == pytest.approx(25/30 - 1)
        raw = e.unwrapped
        raw.state = GliderState(vy=24+wind, wind_y=wind)
        raw.state = raw.glider.step(raw.state, 0, 0, wind_y=wind, thermal_lift=3)
        readings.append(e.observation(None)[7])
        assert raw.state.groundspeed == pytest.approx(24+wind)
        assert raw.state.copy().airspeed == pytest.approx(24)
    assert readings == pytest.approx([24/30-1]*2)


@pytest.mark.parametrize('height,at_finish,expected', [
    (1000, True, 'finished'), (150.1, True, 'landed_out'),
    (150.1, False, 'landed_out'), (1000, False, 'timeout'),
])
def test_deadline_terminal_outcome_and_discounted_shaping(height, at_finish, expected):
    e = SoaringEnv(max_time=1, thermal_density=0, wind_speed=0, shaping_gamma=.995)
    e.reset(seed=12)
    if at_finish:
        e.task.started = True
        e.task.current_waypoint_idx = len(e.task.waypoints)-1
        e.state.x, e.state.y = e.task.current_waypoint.x, e.task.current_waypoint.y
    e.state.alt = height
    phi = e._potential(e.task.distance_to_go(e.state.x, e.state.y))
    e._prev_potential = phi
    e._prev_height = max(height-e.min_altitude, 0)
    _, _, terminated, truncated, info = e.step(np.zeros(2))
    assert terminated and not truncated
    assert info['outcome'] == expected
    assert info['task_finished'] == (expected == 'finished')
    terms = info['reward_terms']
    assert terms['distance'] + terms['height'] == pytest.approx(-10*phi)


def test_scored_deadline_stops_sb3_value_bootstrap():
    vec = DummyVecEnv([lambda: SoaringEnv(max_time=1.0)])
    try:
        vec.seed(4)
        vec.reset()
        _, _, done, (info,) = vec.step(np.zeros((1, 2)))
        assert done[0] and info['outcome'] == 'timeout'
        assert 'terminal_observation' in info
        assert not info['TimeLimit.truncated']
    finally:
        vec.close()


def test_landout_classification_survives_auto_reset(monkeypatch):
    class ShortSecondTask(SoaringEnv):
        def reset(self, **kw):
            self.max_time = 1 if self.state is not None else 1000
            return super().reset(**kw)

    class LevelFlight:
        def predict(self, obs, deterministic):
            return np.zeros((1, 2)), None

    e = ShortSecondTask(start_altitude=155, thermal_density=0, wind_speed=0)
    monkeypatch.setattr(run, 'make_vec', lambda *args: DummyVecEnv([lambda: e]))
    a = SimpleNamespace(eval_seed_base=3, eval_episodes=1)
    rows, _ = run.evaluate(LevelFlight(), a, None, False)
    assert rows[0]['flight_time_s'] > e.max_time
    assert (rows[0]['success'], rows[0]['crash'], rows[0]['timeout']) == (0, 1, 0)


def test_eval_config_restores_run_settings_and_honours_level(tmp_path):
    import json
    cfg = dict(energy_wind=True, pbrs=True, gamma=.97, phi_cap=0, time_penalty=.25,
               wind_sensor='estimate', lift_sensor='off', level='curr', eval_level='test:wind_4')
    path = tmp_path/'config.json'
    path.write_text(json.dumps(cfg))
    a = SimpleNamespace(algo='mlp', obs='ego', reward_mode='energy', frame_stack=1, config=path,
                        level='test:boss', eval_episodes=1, eval_seed_base=123,
                        wind_sensor=None, lift_sensor='vario')
    settings = evaluation_args(a)
    assert settings.eval_level is None and settings.level == 'test:boss'
    vec = run.make_vec(settings, 1, None)
    vec.seed(123)
    vec.reset()
    e = run.base_env(vec)
    assert (e.energy_wind, e.shaping_gamma, e.phi_cap, e.time_penalty) == (True, .97, 0, .25)
    assert (e.wind_sensor, e.lift_sensor) == ('estimate', 'vario')
    vec.close()


def test_lift_limit_uses_one_eager_signature_in_python_and_the_flight_kernel():
    import numba

    from soaring_rl.envs.glider_dynamics import _supported_bank

    assert _supported_bank.signatures == [(numba.float64,) * 7]
    assert _supported_bank.targetoptions["fastmath"] is False

    @numba.njit(fastmath=True)
    def from_flight(bank, speed, mass, area, rho, g, cl_max):
        return _supported_bank(bank, speed, mass, area, rho, g, cl_max)

    for speed in np.linspace(18.0, 25.0, 64):
        direct = _supported_bank(1.0, speed, 500.0, 17.95, 1.225, 9.81, 1.5)
        np.testing.assert_allclose(direct, from_flight(1.0, speed, 500.0, 17.95, 1.225, 9.81, 1.5), rtol=0, atol=2e-15)
