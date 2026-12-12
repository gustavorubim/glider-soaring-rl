"""Energy (potential-based) reward: climbing pays, circling in sink costs, finishing pays."""
import numpy as np

from soaring_rl.envs import SoaringEnv


def _env():
    env = SoaringEnv(task_distance_km=15, thermal_density=0.5, wind_speed=0.0, reward_mode="energy")
    env.reset(seed=3)
    return env


def test_climbing_in_thermal_is_rewarded():
    env = _env()
    t = max(env.thermals.thermals, key=lambda th: th.strength)
    env.state.x, env.state.y, env.state.alt = t.x + 60, t.y, 1000.0
    env._prev_potential = env._potential(env.task.distance_to_go(env.state.x, env.state.y))
    total = sum(env.step(np.array([0.5, -0.6], np.float32))[1] for _ in range(120))
    assert env.state.alt > 1000.0
    assert total > 0


def test_circling_without_lift_is_penalized():
    env = _env()
    env.thermals._thermal_strength[:] = 0.0  # remove all lift
    total = sum(env.step(np.array([0.67, 0.0], np.float32))[1] for _ in range(120))
    assert total < 0


def test_legacy_mode_still_available():
    env = SoaringEnv(task_distance_km=15, reward_mode="legacy")
    env.reset(seed=0)
    _, r, *_ = env.step(env.action_space.sample())
    assert np.isfinite(r)


def test_distance_to_go_is_continuous():
    env = _env()
    d0 = env.task.distance_to_go(env.state.x, env.state.y)
    for _ in range(30):
        env.step(np.array([0.0, 0.0], np.float32))
    d1 = env.task.distance_to_go(env.state.x, env.state.y)
    assert d0 != d1 and 0 < d1 < 2 * env.task.total_distance


def test_wind_aware_potential_matches_plain_in_calm_air():
    plain = _env()
    windy = SoaringEnv(task_distance_km=15, thermal_density=0.5, wind_speed=0.0, reward_mode="energy", energy_wind=True)
    windy.reset(seed=3)
    d = plain.task.distance_to_go(plain.state.x, plain.state.y)
    assert abs(windy._air_distance_to_go() - d) < 1.0


def test_wind_aware_potential_charges_headwind_legs():
    env = SoaringEnv(task_distance_km=15, thermal_density=0.5, wind_speed=5.0, reward_mode="energy", energy_wind=True)
    env.reset(seed=3)
    d = env.task.distance_to_go(env.state.x, env.state.y)
    # a closed course flies some legs into wind, which costs more than the downwind legs save
    assert env._air_distance_to_go() > d


def test_phi_cap_limits_the_potential():
    env = SoaringEnv(task_distance_km=15, thermal_density=0.5, wind_speed=0.0, reward_mode="energy",
                     energy_ld=34.0, phi_cap=0.0)
    env.reset(seed=3)
    env.state.alt = 3000.0   # 2850 m x 34 = 97 km of glide, far more than the 15 km task
    assert env._potential(env.task.distance_to_go(env.state.x, env.state.y)) == 0.0
    env.state.alt = 200.0
    assert env._potential(env.task.distance_to_go(env.state.x, env.state.y)) < 0.0
