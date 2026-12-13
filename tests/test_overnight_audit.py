import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.audit import AuditedFlight  # noqa: E402
from overnight.panels import cases  # noqa: E402


class FalseFinish(gym.Wrapper):
    def step(self, action):
        obs, _, _, _, info = self.env.step(action)
        info["outcome"] = "finished"
        return obs, 1_000_000.0, True, False, info


def test_unearned_finish_rejected_even_with_arbitrarily_high_reward():
    e = AuditedFlight(FalseFinish(SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"])))
    e.reset(seed=7)
    with pytest.raises(ValueError, match="independent endpoint mismatch"):
        e.step(np.zeros(2))


def test_audit_and_flight_are_invariant_to_delivered_reward():
    flights = []
    for neutral in (False, True):
        e = AuditedFlight(
            SoaringEnv(max_time=20, wind_speed=0, thermal_density=0, sky_profile="changing"),
            neutral,
        )
        e.reset(seed=31)
        rs = []
        for i in range(20):
            _, r, done, _, info = e.step(np.array([0.4, 1.0 if i < 10 else -1.0]))
            rs.append(r)
        assert done and info["audit"]["outcome"] == "timeout"
        assert info["audit"]["energy_error"] < 1e-7
        if neutral:
            assert rs == [0.0] * 20
        else:
            assert any(rs)
        flights.append(info["audit"])
    assert flights[0] == flights[1]


def test_discovery_confirmation_and_sealed_seeds_are_disjoint():
    seen = set()
    for panel, n in [
        ("screen", 24),
        ("rank", 80),
        ("confirm", 144),
        ("general", 210),
        ("core", 360),
        ("stress", 150),
    ]:
        seeds = {seed for _, _, _, seed in cases(panel)}
        assert len(seeds) == n and seen.isdisjoint(seeds)
        seen.update(seeds)


def test_teleport_invalidates_an_otherwise_ordinary_step():
    class ArtificialDisplacement(gym.Wrapper):
        def step(self, action):
            obs, r, done, trunc, info = self.env.step(action)
            self.unwrapped.state.x += 300
            return obs, r, done, trunc, info

    e = AuditedFlight(ArtificialDisplacement(SoaringEnv()))
    e.reset(seed=3)
    with pytest.raises(ValueError, match="ground displacement"):
        e.step(np.zeros(2))
