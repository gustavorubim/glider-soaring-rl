import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.mission import MissionReward, utility  # noqa: E402


class InflatedReward(gym.RewardWrapper):
    def reward(self, reward):
        return 1000000.0


@pytest.mark.parametrize("mode", ["terminal", "potential"])
def test_full_episode_payoff_is_fixed_by_physical_outcome(mode):
    env = MissionReward(
        InflatedReward(
            SoaringEnv(max_time=90, thermal_density=0, wind_speed=0, sky_profile="changing")
        ),
        mode,
    )
    env.reset(seed=64)
    start = env.start_phi
    total = 0.0
    for tick in range(90):
        _, r, d, t, info = env.step(np.array([0.4, 1.0 if tick % 20 < 10 else -1.0]))
        if mode == "terminal" and not d:
            assert r == 0
        total += r
    assert d and not t and info["audit"]["outcome"] == "timeout"
    assert total + start == pytest.approx(-1.0)
    assert utility(dict(outcome="finished", seconds=600, limit=1200, safe=1)) == 1.375
    assert utility(dict(outcome="landed_out")) == -1.0


def test_clearance_cost_keeps_every_finish_above_every_failure():
    low = dict(outcome="finished", seconds=600, limit=600, safe=0, low_s=180)
    assert utility(low, 0.75) == 0.25
    assert utility(dict(low, low_s=500), 0.75) == 0.25
    assert utility(dict(low, low_s=90), 0.75) == 0.625
    assert (
        utility(dict(outcome="landed_out"), 0.75) == utility(dict(outcome="timeout"), 0.75) == -1.0
    )
    with pytest.raises(ValueError, match="clearance weight"):
        MissionReward(SoaringEnv(), "potential", 0.751)


def test_time_depth_cost_distinguishes_prolonged_breaches_and_keeps_terminal_order():
    flight = dict(outcome="finished", seconds=10000, limit=10000, safe=0, low_s=180, min_alt=285)

    def score(**kw):
        return utility(dict(flight, **kw), 0.75, "time_depth")

    assert score(low_s=974) < score(low_s=300) < score(low_s=180)
    assert score(min_alt=171) < score(min_alt=250) < score(min_alt=285)
    assert score(low_s=10000, min_alt=150) > 0.25
    assert utility(dict(outcome="landed_out"), 0.75, "time_depth") == -1.0


def test_safe_clock_only_rewards_elapsed_improvements_after_a_reserve_preserving_finish():
    safe = dict(outcome="finished", seconds=500, limit=1000, safe=1)
    assert utility(safe, safe_speed=1.0) == 1.75
    assert utility(dict(safe, seconds=1000), safe_speed=1.0) == 1.25
    assert utility(dict(safe, safe=0, seconds=1), safe_speed=1.0) == 1.0
    assert utility(dict(safe, safe=0, seconds=900), safe_speed=1.0) == 1.0
    assert utility(dict(outcome="timeout"), safe_speed=1.0) == -1.0


def test_running_exposure_changes_step_feedback_but_preserves_a_low_flights_total_return():
    def env(dense):
        return MissionReward(
            SoaringEnv(start_altitude=305, max_time=90, thermal_density=0, wind_speed=0),
            "potential",
            0.70,
            "time_depth",
            1.0,
            dense,
        )

    a, b = env(False), env(True)
    a.reset(seed=144)
    b.reset(seed=144)
    ra = []
    rb = []
    while True:
        action = np.asarray((0.0, 0.0), np.float32)
        _, x, done_a, _, ia = a.step(action)
        _, y, done_b, _, ib = b.step(action)
        ra.append(x)
        rb.append(y)
        assert done_a == done_b
        if done_a:
            break
    assert ia["audit"] == ib["audit"] and ia["audit"]["low_s"] > 0
    assert any(abs(x - y) > 1e-6 for x, y in zip(ra[:-1], rb[:-1], strict=True))
    assert sum(ra) == pytest.approx(sum(rb), abs=1e-10)
    assert sum(rb) + b.start_phi == pytest.approx(-1.0)
