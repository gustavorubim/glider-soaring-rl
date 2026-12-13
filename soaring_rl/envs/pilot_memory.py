"""Causal lift history derived from cockpit and GPS measurements."""

import math

import gymnasium as gym
import numpy as np


class PilotMemory(gym.ObservationWrapper):
    """Append measured lift trends and a wind-corrected recent positive-lift centroid."""

    def __init__(self, env):
        super().__init__(env)
        n = env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(n + 8,), dtype=np.float32)

    def reset(self, **kwargs):
        self.previous = None
        self.mass = self.moment_x = self.moment_y = 0.0
        self.air_x = self.air_y = 0.0
        self.short = self.long = self.gross = self.variation = 0.0
        return super().reset(**kwargs)

    def observation(self, obs):
        e = self.unwrapped
        s = e.state
        if self.previous is not None:
            wx, wy = e.sensed_wind(e.pilot_altitude)
            self.air_x += s.x - self.previous[0] - e.dt * wx
            self.air_y += s.y - self.previous[1] - e.dt * wy
        self.previous = (s.x, s.y)
        lift = e.sensed_lift
        self.short += (lift - self.short) * e.dt / (5.0 + e.dt)
        self.long += (lift - self.long) * e.dt / (35.0 + e.dt)
        self.gross += (e.pilot_climb - self.gross) * e.dt / (15.0 + e.dt)
        self.variation += (abs(lift - self.long) - self.variation) * e.dt / (20.0 + e.dt)
        decay = math.exp(-e.dt / 24.0)
        weight = max(lift - 0.35, 0.0) * e.dt
        self.mass = decay * self.mass + weight
        self.moment_x = decay * self.moment_x + weight * self.air_x
        self.moment_y = decay * self.moment_y + weight * self.air_y
        dx = dy = 0.0
        if self.mass > 1.0:
            dx = self.moment_x / self.mass - self.air_x
            dy = self.moment_y / self.mass - self.air_y
        sn, cs = math.sin(s.heading), math.cos(s.heading)
        attrs = [
            self.short / 3,
            self.long / 3,
            self.gross / 3,
            (self.short - self.long) / 2,
            self.variation / 2,
            math.tanh((dx * sn + dy * cs) / 180),
            math.tanh((dx * cs - dy * sn) / 180),
            math.tanh(self.mass / 18),
        ]
        return np.concatenate((obs, np.asarray(attrs, np.float32)))
