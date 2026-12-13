"""Left/right symmetry of cockpit observations and bank commands."""

import gymnasium as gym
import numpy as np


def permutation(frame_width, frames=1):
    if frame_width not in (63, 71):
        raise ValueError(
            "reflection requires ego wind, the full 7x7 cue grid, and optional lift history"
        )
    index = np.arange(frame_width)
    index[14:63] = index[14:63].reshape(7, 7)[:, ::-1].ravel()
    sign = np.ones(frame_width, np.float32)
    sign[[0, 8, 9, 13]] = -1  # bearing sine, bank, turn rate, crosswind
    if frame_width == 71:
        sign[69] = -1  # lateral centroid of observed lift
    return np.concatenate([index + frame_width * i for i in range(frames)]), np.tile(sign, frames)


class MirroredCockpit(gym.Wrapper):
    """A training episode can be presented in the reflected pilot coordinate system."""

    def __init__(self, env):
        super().__init__(env)
        self.index, self.sign = permutation(env.observation_space.shape[0])
        self.presentation_rng = np.random.default_rng()
        self.mirrored = False

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.presentation_rng = np.random.default_rng([seed, 14563])
        self.mirrored = bool(self.presentation_rng.integers(2))
        obs, info = self.env.reset(seed=seed, options=options)
        return self.reflect(obs), info

    def reflect(self, obs):
        return obs[self.index] * self.sign if self.mirrored else obs

    def step(self, action):
        if self.mirrored:
            action = action.copy()
            action[0] *= -1
        obs, r, term, trunc, info = self.env.step(action)
        return self.reflect(obs), r, term, trunc, info
