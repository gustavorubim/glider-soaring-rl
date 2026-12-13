"""Causal simulator instruments. All quantities in SI, angles clockwise from north."""

import math
from collections import deque
from functools import lru_cache

import gymnasium as gym
import numpy as np

GROUPS = ("lift", "center", "speed", "arrival")
MASKS = {
    "base": (),
    "full": GROUPS,
    **{k: (k,) for k in GROUPS},
    **{"no_" + k: tuple(g for g in GROUPS if g != k) for k in GROUPS},
}


@lru_cache
def gains():
    # Steady-state update. Atmospheric lift, persistent trend and lagged instrument.
    f = np.array([[1, 0.78, 0], [0, 0.78, 0], [0.32, 0.32 * 0.78, 0.68]])
    p = np.eye(3)
    for _ in range(100):
        p = f @ p @ f.T + np.diag([0.015, 0.004, 0.001])
        k = p[:, 2] / (p[2, 2] + 0.15**2)
        p -= np.outer(k, p[2])
    return (*map(float, k), math.sqrt(p[0, 0]))


class Vario:
    def __init__(self):
        self.w = self.dv = self.z = 0.0

    def update(self, netto):
        a, b, c, sd = gains()
        self.dv *= 0.78
        self.w += self.dv
        self.z += 0.32 * (self.w - self.z)
        error = netto - self.z
        self.w += a * error
        self.dv += b * error
        self.z += c * error
        return self.w, self.dv, sd, error


def mc(polar, along, cross, climb):
    best = (math.inf, 0)
    for v, sink in polar:
        if abs(cross) >= v:
            continue
        g = math.sqrt(v * v - cross * cross) + along
        if g > 1:
            best = min(best, ((1 + sink / max(0.1, climb)) / g, v))
    return best[1]


class Computer:
    def __init__(self):
        self.vario = Vario()
        self.history = deque(maxlen=32)
        self.wind = 0j
        self.climb = 1.0
        self.wx = self.wy = None

    def update(self, e, guide):
        s = e.state
        wx, wy = e.sensed_wind(s.alt)
        if self.wx is None:
            self.wx, self.wy = wx, wy
        self.wx += 0.15 * (wx - self.wx)
        self.wy += 0.15 * (wy - self.wy)
        w, dw, _, err = self.vario.update(e.sensed_lift)
        pos = complex(s.x, s.y) - self.wind
        self.wind += complex(wx, wy)
        weight = max(0.0, w - 0.35) ** 2
        self.history.append((pos, weight))
        total = sum(a for _, a in self.history)
        offset = sum((p - pos) * a for p, a in self.history) / max(total, 0.1)
        sh, ch = math.sin(s.heading), math.cos(s.heading)
        if abs(s.bank) > 0.4 and e.pilot_climb > 0.2:
            self.climb += 0.025 * (min(e.pilot_climb, 4) - self.climb)
        wp = e.task.current_waypoint or e.task.waypoints[-1]
        dx, dy = wp.x - s.x, wp.y - s.y
        dist = max(1.0, math.hypot(dx, dy))
        along = (wx * dx + wy * dy) / dist
        cross = (wx * dy - wy * dx) / dist
        self.choice = mc(guide.speeds, along, cross, self.climb)

        def cost(d, u, v):
            q = wx * v - wy * u
            g = math.sqrt(max(0, 24**2 - q * q)) + wx * u + wy * v
            return d * guide.speeds[-1][1] / max(1, g)

        near = e.pilot_altitude - 300 - cost(dist, dx / dist, dy / dist)
        far = near - sum(cost(*leg) + 28 for leg in guide.legs[e.task.current_waypoint_idx :])
        return dict(
            lift=(
                w / 3,
                dw,
                err,
                (self.wx * sh + self.wy * ch) / 10,
                (self.wx * ch - self.wy * sh) / 10,
            ),
            center=(
                (offset.real * sh + offset.imag * ch) / 300,
                (offset.real * ch - offset.imag * sh) / 300,
                min(1, total / 10),
            ),
            speed=((self.choice - 24) / 10, self.climb / 3, along / 10, cross / 10),
            arrival=(near / 1000, far / 1000, float(far > 0)),
        )


class Cockpit(gym.ObservationWrapper):
    def __init__(self, env, group):
        super().__init__(env)
        self.active = MASKS[group]
        self.guide = env.env
        assert env.observation_space.shape == (63,)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (78,), np.float32)

    def reset(self, **kwargs):
        self.computer = Computer()
        return super().reset(**kwargs)

    def observation(self, obs):
        parts = self.computer.update(self.unwrapped, self.guide)
        out = np.empty(78, np.float32)
        out[:63] = obs
        i = 63
        for k, val in parts.items():
            out[i : i + len(val)] = val if k in self.active else 0
            i += len(val)
        out[63:] = out[63:].clip(-10, 10)
        return out
