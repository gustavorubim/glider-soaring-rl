"""Named rewards for the original environment."""

import numpy as np
import pytest

from soaring_rl.envs.rewards import REWARDS, require_reward, set_reward
from soaring_rl.envs.soaring_env import SoaringEnv


def test_training_needs_a_named_reward():
    env = SoaringEnv()
    with pytest.raises(ValueError):
        require_reward(env)
    with pytest.raises(KeyError):
        set_reward(env, "typo")
    assert set_reward(env, "surplus34") is env
    assert require_reward(env) == "surplus34"
    env.energy_ld = 20.0
    with pytest.raises(ValueError):
        require_reward(env)


def test_the_default_is_the_known_bad_setting():
    env = SoaringEnv()
    assert all(getattr(env, k) == v for k, v in REWARDS["glide20"].items())


def test_the_named_rewards_pay_differently():
    total = {}
    for name in REWARDS:
        env = set_reward(SoaringEnv(), name)
        env.reset(seed=3)
        total[name] = sum(env.step(np.zeros(env.action_space.shape, np.float32))[1] for _ in range(60))
    assert total["glide20"] != pytest.approx(total["surplus34"])
