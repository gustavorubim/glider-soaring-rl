"""Select training conditions from earlier audited training outcomes, independently of policy reward."""

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

from soaring_rl.envs.night_scenarios import NIGHT_LEVELS

FAMILIES = ("easy", "ordinary", "sparse", "wind", "many", "combined", "long")


class GroupCurriculum:
    def __init__(self, mode, log_path=None, lift_sensor=None, wind_sensor=None):
        if mode not in ("uniform", "failure", "frontier"):
            raise ValueError(mode)
        self.mode = mode
        self.started = np.zeros(len(FAMILIES), np.int64)
        self.episodes = np.zeros(len(FAMILIES), np.int64)
        self.success = np.zeros(len(FAMILIES), np.float64)
        self.effective = np.zeros(len(FAMILIES), np.float64)
        self.decay = np.exp(-1 / 30)
        self.log_path = Path(log_path) if log_path else None
        self.sensor = {
            k: v
            for k, v in [("lift_sensor", lift_sensor), ("wind_sensor", wind_sensor)]
            if v is not None
        }
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(
                    ["completed_episode", "family", "outcome", "safe", "next_probabilities"]
                )

    def probabilities(self):
        n = len(FAMILIES)
        if self.started.min() < 2:
            due = (self.started == self.started.min()).astype(float)
            return due / due.sum()
        p = (self.success + 2.0) / (self.effective + 4.0)
        if self.mode == "uniform":
            priority = np.ones(n)
        elif self.mode == "failure":
            priority = np.exp(4 * (1.0 - p))
        else:
            # Center the refinement budget on tasks that still have some probability
            # of success. Near-impossible groups retain their uniform allocation.
            priority = p * (1.0 - p) ** 2
        return 0.50 / n + 0.50 * priority / priority.sum()

    def __call__(self, rng):
        i = int(rng.choice(len(FAMILIES), p=self.probabilities()))
        self.started[i] += 1
        family = FAMILIES[i]
        cfg = NIGHT_LEVELS[family](rng)
        cfg.update(self.sensor)
        cfg["training_family"] = family
        return cfg

    def record(self, family, audit):
        i = FAMILIES.index(family)
        self.episodes[i] += 1
        self.effective[i] = self.decay * self.effective[i] + 1.0
        self.success[i] = self.decay * self.success[i] + (audit["outcome"] == "finished")
        if self.log_path:
            with self.log_path.open("a", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(
                    [
                        int(self.episodes.sum()),
                        family,
                        audit["outcome"],
                        audit["safe"],
                        " ".join(f"{p:.5f}" for p in self.probabilities()),
                    ]
                )


class ObserveTrainingGroup(gym.Wrapper):
    def __init__(self, env, curriculum):
        super().__init__(env)
        self.curriculum = curriculum

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if term or trunc:
            self.curriculum.record(self.unwrapped.task_meta["training_family"], info["audit"])
        return obs, r, term, trunc, info
