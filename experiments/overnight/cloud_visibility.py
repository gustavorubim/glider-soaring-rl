"""Episode-level cue availability for training a glider to fly cloudless tasks."""

import gymnasium as gym
import numpy as np

from soaring_rl.envs.clouds import N_MAP
from soaring_rl.envs.wrappers import EgocentricObservationWrapper


class CloudVisibility(gym.Wrapper):
    def __init__(self, env, probability):
        if not isinstance(env, EgocentricObservationWrapper) or not env.cloud_map:
            raise ValueError("cloud visibility requires the egocentric cloud observation")
        if not 0 <= probability <= 1:
            raise ValueError("cloudless probability must be in [0,1]")
        super().__init__(env)
        start = env.N_FEATURES + 2 * int(env.wind)
        self.cloud_cells = slice(start, start + N_MAP)
        self.probability = probability
        self.rng = np.random.default_rng()
        self.cloudless = False

    def visible(self, obs):
        if not self.cloudless:
            return obs
        result = obs.copy()
        result[self.cloud_cells] = 0
        return result

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng([seed, 48218])
        self.cloudless = self.rng.random() < self.probability
        return self.visible(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return self.visible(obs), reward, term, trunc, info
