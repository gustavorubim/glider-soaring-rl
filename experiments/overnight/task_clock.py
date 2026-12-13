"""Change an actual task deadline independently of its sky and show the budget on the cockpit clock."""

import gymnasium as gym
import numpy as np


class TaskClock(gym.Wrapper):
    def __init__(self, env, fraction, *, randomize):
        if not 0 < fraction <= 1:
            raise ValueError("deadline fraction must be in (0,1]")
        super().__init__(env)
        self.fraction = fraction
        self.randomize = randomize
        self.scale = 1.0
        self.rng = np.random.default_rng()
        raw = self.unwrapped
        self.nominal = float(raw.max_time)
        self.sampler = raw.task_sampler
        if self.sampler is not None:
            raw.task_sampler = self.sample_task

    def sample_task(self, rng):
        task = self.sampler(rng)
        self.nominal = float(task["max_time"])
        return {**task, "max_time": self.nominal * self.scale, "nominal_max_time": self.nominal}

    def clock(self, obs):
        if self.scale == 1:
            return obs
        result = obs.copy()
        # The initial indication encodes which fraction of the ordinary task budget is available.
        e = self.unwrapped
        result[10] = (e.max_time - e.time) / self.nominal
        return result

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng([seed, 58913])
        self.scale = self.fraction
        if self.randomize:
            self.scale = (
                1.0 if self.rng.random() < 0.5 else float(self.rng.uniform(self.fraction, 1.0))
            )
        if self.sampler is None:
            self.unwrapped.max_time = self.nominal * self.scale
        obs, info = self.env.reset(seed=seed, options=options)
        return self.clock(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.clock(obs), reward, terminated, truncated, info
