"""Training-only replay of hard, independently solvable scenarios."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from overnight.audit import fingerprint


class TrainingReplay(gym.Wrapper):
    def __init__(self, env, bank, probability, level, profile):
        super().__init__(env)
        data = json.loads(Path(bank).read_text())
        if level != data["level"] or profile != data["profile"] or not 0 <= probability <= 1:
            raise ValueError("incompatible replay bank distribution or probability")
        self.rows = data["scenarios"]
        if not self.rows or any(not 100000000 <= r["seed"] < 180000000 for r in self.rows):
            raise ValueError("bank contains a seed outside the dedicated demonstration namespace")
        self.probability = probability
        weights = np.asarray([r["weight"] for r in self.rows], float)
        self.weights = weights / weights.sum()
        self.random = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.random = np.random.default_rng([seed, 39287])
        use = self.random.random() < self.probability
        case = self.rows[self.random.choice(len(self.rows), p=self.weights)]
        fresh = int(self.random.integers(180000000, 190000000))
        obs, info = self.env.reset(seed=case["seed"] if use else fresh, options=options)
        if use and fingerprint(self.unwrapped) != case["fingerprint"]:
            raise ValueError("replay reset did not reproduce the demonstration scenario")
        return obs, info
