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
    Handles dimension mismatch when new features are added (e.g., thermal_lift).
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

        # Handle dimension mismatch (e.g., 12D normalizer with 13D observations)
        self._obs_dim = shape[0]
        self._norm_dim = len(normalizer.mean) if normalizer.mean is not None else self._obs_dim
        self._extended_mean = None
        self._extended_std = None

        if self._norm_dim < self._obs_dim and normalizer.mean is not None:
            # Extend normalizer stats for new features
            # New features get mean=0, std=1 (no normalization effect)
            extra_dims = self._obs_dim - self._norm_dim
            self._extended_mean = np.concatenate([
                normalizer.mean,
                np.zeros(extra_dims, dtype=np.float32)
            ])
            self._extended_std = np.concatenate([
                normalizer.std,
                np.ones(extra_dims, dtype=np.float32)
            ])
            print(f"  Extended normalizer from {self._norm_dim}D to {self._obs_dim}D")

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)

        # Use extended stats if available
        if self._extended_mean is not None:
            if obs.ndim == 1:
                return ((obs - self._extended_mean) / self._extended_std).astype(np.float32)
            return ((obs - self._extended_mean) / self._extended_std).astype(np.float32)

        # Otherwise use original normalizer
        if obs.ndim == 1:
            return self.normalizer.transform(obs[None, :])[0].astype(np.float32)
        return self.normalizer.transform(obs).astype(np.float32)


def load_normalizer(path: str) -> StateNormalizer:
    """Load a StateNormalizer from a .npz file."""
    normalizer = StateNormalizer()
    normalizer.load(path)
    return normalizer
