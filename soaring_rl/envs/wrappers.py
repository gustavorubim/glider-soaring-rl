"""
Environment wrappers for observation normalization.
"""

from typing import Optional

import gymnasium as gym
import numpy as np

from ..data.preprocessing import StateNormalizer


class NormalizedObservationWrapper(gym.ObservationWrapper):
    """
    Apply a fixed StateNormalizer to observations.

    Ensures RL sees the same normalized feature scale as IL.
    """

    def __init__(self, env: gym.Env, normalizer: StateNormalizer):
        super().__init__(env)
        self.normalizer = normalizer
        shape = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=shape,
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim == 1:
            return self.normalizer.transform(obs[None, :])[0].astype(np.float32)
        return self.normalizer.transform(obs).astype(np.float32)


def load_normalizer(path: str) -> StateNormalizer:
    """Load a StateNormalizer from a .npz file."""
    normalizer = StateNormalizer()
    normalizer.load(path)
    return normalizer
