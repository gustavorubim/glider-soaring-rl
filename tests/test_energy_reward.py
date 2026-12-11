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
