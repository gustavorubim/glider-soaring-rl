"""Delayed optical observations for direct PPO and lift prediction."""

import math

import numpy as np
import torch
import world_sense as W
from numba import njit
from world_thermal_route import BINS, CAMERA, expose

from soaring_rl.world import cockpit
from soaring_rl.world import flight as f

TOP = cockpit.NAMES.index("top")
WIDTH = 7 * 4 + 2


class Camera:
    """Capture pose with each exposure. No current frame is delivered until the next tick."""

    def __init__(self, n):
        self.tick = np.zeros(n, int)
        self.rng = np.zeros(n, np.uint64)
        self.pending = np.zeros((n, BINS, 4))
        self.pose = np.zeros((n, 3))
        self.frame = np.zeros_like(self.pending)
        self.origin = np.zeros_like(self.pose)

    def reset(self, ended):
        for a in (self.tick, self.rng, self.pending, self.frame, self.pose, self.origin):
            a[ended] = 0

    def read(self, flt, obs):
        limit, period = CAMERA["camera"]
        for i in np.flatnonzero(self.tick == 0):
            if flt.names[i] is not None:
                self.rng[i] = (flt.names[i]["seed"] * 743057 + 7021) % (1 << 62)
        get = self.tick % period == 1
        self.frame[get], self.origin[get] = self.pending[get], self.pose[get]
        due = np.flatnonzero((self.tick % period == 0) & (obs[:, 9] > 0))
        if len(due):
            self.pending[due] = expose(due, flt.st, flt.pr, flt.sky, flt.book.W, self.rng, limit)
            self.pose[due, 0] = flt.st[due, f.S_GX]
            self.pose[due, 1] = flt.st[due, f.S_GY]
            self.pose[due, 2] = np.maximum(150, obs[due, TOP] * 2000 - obs[due, 12] * 1000)
        age = ((self.tick - 1) % period + 1) * W.SECONDS
        self.tick += 1
        return relative(self.frame, self.origin, age, flt.st, flt.course())


@njit(cache=True)
def relative(frame, origin, age, st, course):
    """Dead-reckon observed cloud positions from GPS, estimated wind and forecast ceiling."""
    out = np.zeros((len(age), BINS, 6), np.float32)
    for i in range(len(age)):
        x, y, dz = origin[i]
        x += age[i] * st[i, f.S_WE] - st[i, f.S_GX]
        y += age[i] * st[i, f.S_WN] - st[i, f.S_GY]
        east, north = course[i]
        for j in range(BINS):
            b, e, size, growth = frame[i, j]
            if size <= 0:
                continue
            d = min(6000, max(300, dz / math.tan(max(0.05, min(1.5, e)))))
            u, v = x + d * math.sin(b), y + d * math.cos(b)
            out[i, j, 0] = u * east + v * north
            out[i, j, 1] = u * north - v * east
            out[i, j, 2] = min(3.0, size * 12)
            out[i, j, 3] = growth
            out[i, j, 4] = e
            out[i, j, 5] = age[i] / 20
    return out


@njit(cache=True)
def optical(clouds):
    """Strongest angular detection in each of seven sectors relative to the next leg."""
    out = np.zeros((len(clouds), WIDTH), np.float32)
    for i in range(len(clouds)):
        for x, y, size, growth, elevation, age in clouds[i]:
            if size <= 0 or x < 100:
                continue
            angle = math.atan2(y, x)
            j = round(angle / 0.25)
            if abs(j) > 3:
                continue
            k = 4 * (j + 3)
            if out[i, k] < size:
                out[i, k] = size
                out[i, k + 1] = growth * 2
                out[i, k + 2] = min(2.5, math.hypot(x, y) / 2000)
                out[i, k + 3] = elevation * 2
            out[i, -2] = age
            out[i, -1] += size * math.sin(angle)
    return out


def extend(obs, clouds):
    extra = optical(clouds) if clouds is not None else np.zeros((len(obs), WIDTH), np.float32)
    return np.concatenate((obs, extra), axis=1)


class Visual(W.Flyer):
    def __init__(self, pilot, arm, model=None, device="cuda"):
        super().__init__(pilot, device)
        self.arm, self.model = arm, model
        self.camera = None

    @torch.no_grad()
    def __call__(self, obs, flt):
        if self.arm == "control":
            return super().__call__(extend(obs, None), flt)
        if self.camera is None:
            self.camera = Camera(flt.n)
        clouds = self.camera.read(flt, obs)
        if self.arm == "direct":
            return super().__call__(extend(obs, clouds), flt)
        from world_visual_predict import steer

        kind, act = super().__call__(obs, flt)
        steer(self.model, kind, act, clouds, obs, flt.st)
        return kind, act

    def reset(self, ended):
        if self.camera is not None:
            self.camera.reset(ended)
        super().reset(ended)
