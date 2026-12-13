"""run.py --init-frame-stack: a deeper frame stack starts as an exact copy of the source policy."""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'experiments'))
from run import deepen_stack, source_stack  # noqa: E402


def test_deepened_policy_acts_like_the_source():
    src = PPO.load(REPO / 'models' / 'cloud_map_agent' / 'model.zip', device='cpu')
    per = src.observation_space.shape[0] // 4

    class Stub(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (per * 8,), np.float32)
        action_space = src.action_space

    dst = PPO('MlpPolicy', Stub(), device='cpu',
              policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
    dst.policy.load_state_dict(deepen_stack(src.policy.state_dict(), dst.policy.state_dict(), 4, 8))

    x = np.random.default_rng(0).standard_normal((16, per * 8)).astype(np.float32)
    a8, _ = dst.predict(x, deterministic=True)
    a4, _ = src.predict(x[:, per * 4:], deterministic=True)   # the newest 4 frames
    assert np.allclose(a8, a4)
    with torch.no_grad():
        v8 = dst.policy.predict_values(torch.tensor(x))
        v4 = src.policy.predict_values(torch.tensor(x[:, per * 4:]))
    assert torch.allclose(v8, v4)


def test_source_layout_is_inferred_and_conflicting_layouts_fail(tmp_path):
    path = tmp_path / "model.zip"
    (tmp_path / "config.json").write_text('{"frame_stack":4}')
    assert source_stack(path, 0, 252, 504, 8) == 4
    with pytest.raises(ValueError, match="conflicts"):
        source_stack(path, 8, 252, 504, 8)
    with pytest.raises(ValueError, match="supply"):
        source_stack(tmp_path / "unknown" / "model.zip", 0, 252, 504, 8)
