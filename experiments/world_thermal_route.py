"""Independent cloud-camera simulator and route choices. Oracles are diagnostic references only."""

import math

import numpy as np
import world_sense as W
from numba import njit, prange

from soaring_rl.world import air, cockpit
from soaring_rl.world import flight as f

CAMERA = {"camera": (5000.0, 2), "short": (2500.0, 2), "slow": (5000.0, 6)}
ORACLES = ("local", "lookahead")
BINS = 15
FOV = math.pi / 3


@njit(cache=True)
def cloud(age, size):
    # Optical development, with persistence after the updraft starts to die.
    return (
        air.smooth((age - 0.22) / 0.2)
        * (1 - 0.5 * air.smooth((age - 0.85) / 0.15))
        * min(1.0, max(0.0, (size - 0.7) / 0.9))
    )


@njit(parallel=True, cache=True)
def expose(ids, st, pr, sky, weather, rng, limit):
    """Renderer only. Outputs bearing, elevation, angular size and apparent growth in occupied sectors.

    Opaque foreground wins at the same bearing. Recorded LES has no matched camera, so fail dark.
    No labels, core identifiers, true range or atmospheric velocities leave the renderer.
    """
    out = np.zeros((len(ids), BINS, 4))
    for row in prange(len(ids)):
        i = ids[row]
        s, sk = st[i], sky[i]
        if sk[air.KIND] > 0.5 or s[f.S_CBASE] < 100 or f.rnd(rng, i) < 0.12:
            continue
        veil = f.weather(
            weather,
            int(pr[i, f.P_DAY]),
            1,
            f.CLOUD,
            s[f.S_X],
            s[f.S_Y],
            s[f.S_T] + pr[i, f.P_T_SHIFT],
        )
        visible = limit * (0.68 + 0.32 * f.rnd(rng, i))
        height = s[f.S_CBASE] - s[f.S_H] + s[f.S_GND]
        if height < 60:
            continue
        cell = sk[air.CELL]
        u, v = s[f.S_X] - s[f.S_DX], s[f.S_Y] - s[f.S_DY]
        nearest = np.full(BINS, 1e9)
        for a in range(math.floor((u - limit) / cell) - 1, math.floor((u + limit) / cell) + 2):
            for b in range(math.floor((v - limit) / cell) - 1, math.floor((v + limit) / cell) + 2):
                x, y, age, size, rf, _, _ = air.slot(sk, a, b, s[f.S_T], s[f.S_DX], s[f.S_DY])
                r = math.hypot(x - u, y - v)
                if r < 250 or r > visible or size <= 0:
                    continue
                rel = f.angle(math.atan2(x - u, y - v) - s[f.S_HDG])
                opacity = cloud(age, size)
                if (
                    abs(rel) > FOV
                    or opacity < 0.15
                    or f.rnd(rng, i) < 0.10 + 0.003 * veil + 0.18 * (r / limit) ** 2
                ):
                    continue
                rel += 0.055 * f.gauss(rng, i)
                j = int((rel + FOV) * BINS / (2 * FOV))
                if j < 0 or j >= BINS or nearest[j] < r:
                    continue
                nearest[j] = r
                out[row, j, 0] = s[f.S_HDG] + rel
                out[row, j, 1] = max(0.04, math.atan2(height, r) + 0.04 * f.gauss(rng, i))
                out[row, j, 2] = max(
                    0.001,
                    math.atan2(rf * sk[air.RADIUS] * s[f.S_TOP] * opacity, r)
                    + 0.018 * f.gauss(rng, i),
                )
                # Approximate optical expansion over the preceding minute, including classification error.
                early = cloud(max(0.0, age - 60 / sk[air.PERIOD]), size)
                out[row, j, 3] = max(-1.0, min(1.0, (opacity - early) * 3 + 0.32 * f.gauss(rng, i)))
    return out


def visual(frame, obs, st, course, offset, age):
    """Infer distance from apparent elevation and forecast cloud base. Use only delivered data."""
    bearing, elev, size, growth = frame.transpose(2, 0, 1)
    base = obs[:, cockpit.NAMES.index("top")]
    dz = np.maximum(150, base * 2000 - obs[:, 12] * 1000)
    distance = np.clip(dz[:, None] / np.tan(np.clip(elev, 0.05, 1.5)), 300, 6000)
    along = (
        distance * np.cos(bearing - course[:, None])
        - age[:, None] * np.maximum(12.0, st[:, f.S_TAS])[:, None]
    )
    across = distance * np.sin(bearing - course[:, None])
    delta = np.arctan2(across, along)
    score = np.minimum(size * 5, 1) + 0.28 * growth - 0.85 * np.abs(delta) - 0.000045 * distance
    score[(size <= 0) | (along < 300) | (np.abs(delta) > 0.65)] = -1
    b = np.argmax(score, 1)
    i = np.arange(len(obs))
    steer = np.clip(delta[i, b] - offset, -0.28, 0.28)
    trust = np.clip((score[i, b] - 0.10) * 1.3, 0, 0.85) * np.exp(-age / 95.0)
    return trust * steer


@njit(cache=True)
def forecast(W, day, x, y, t):
    # Only the preflight forecast cycle. Measure expected usable climb and future depth.
    w = f.weather(W, day, 0, f.WST, x, y, t)
    top = f.ceiling(f.weather(W, day, 0, f.ZI, x, y, t), f.weather(W, day, 0, f.LCL, x, y, t))
    return 0.60 * w + 0.00035 * top


@njit(cache=True)
def oracle(s, sk, vol, meta, x, y, lead):
    # Ineligible: samples unresolved lift using hidden drift, location and sky evolution.
    u, v = f.drift(s)
    z = max(280.0, s[f.S_H] - s[f.S_GND] - 0.85 * lead)
    return air.vertical(
        sk,
        vol,
        meta,
        x,
        y,
        z,
        s[f.S_T] + lead,
        s[f.S_DX] + u * lead,
        s[f.S_DY] + v * lead,
        s[f.S_WST],
        s[f.S_TOP],
    )


@njit(cache=True, parallel=True)
def search(ids, st, pr, sky, weather, vol, meta, course, offset, mode):
    """Nine initial tracks. Re-plan in 30 s. Forecast and lookahead evaluate three onward tracks."""
    changes = np.zeros(len(ids))
    for row in prange(len(ids)):
        i = ids[row]
        s = st[i]
        day = int(pr[i, f.P_DAY])
        best, chosen = -1e12, 0.0
        base = offset[i]
        for k in range(-4, 5):
            d = k * 0.13
            theta = course[i] + d
            front, peak = 0.0, 0.0
            for h in range(1, 7):
                dist = 800.0 * h
                x, y = s[f.S_GX] + dist * math.sin(theta), s[f.S_GY] + dist * math.cos(theta)
                if mode == 0:
                    w = forecast(weather, day, x, y, s[f.S_T] + dist / 28)
                else:
                    w = oracle(s, sky[i], vol, meta, x, y, 0.0 if mode == 1 else dist / 28)
                front += w / 6
                peak = max(peak, w)
            future = 0.0
            if mode != 1:
                future = -1e9
                for turn in (-0.32, 0.0, 0.32):
                    onward = course[i] - 0.45 * d + turn
                    total = 0.0
                    for j in range(1, 5):
                        dx, dy = x + 1200 * j * math.sin(onward), y + 1200 * j * math.cos(onward)
                        eta = (4800 + 1200 * j) / 28
                        if mode == 0:
                            total += forecast(weather, day, dx, dy, s[f.S_T] + eta) / 4
                        else:
                            total += oracle(s, sky[i], vol, meta, dx, dy, eta) / 4
                    future = max(future, total - 0.45 * turn * turn)
            score = front + 0.38 * peak + 0.56 * future - 0.68 * d * d - 0.38 * (d - base) ** 2
            if score > best:
                best, chosen = score, d
        changes[row] = 0.65 * min(0.48, max(-0.48, chosen - base))
    return changes


class Route(W.Flyer):
    def __init__(self, p, arm):
        super().__init__(p)
        self.arm = arm
        self.age = None

    def __call__(self, obs, flt):
        kind, a = super().__call__(obs, flt)
        if self.age is None:
            self.age = np.zeros(flt.n, int)
            self.delta = np.zeros(flt.n)
            self.frame = np.zeros((flt.n, BINS, 4))
            self.pending = np.zeros_like(self.frame)
            self.rng = np.zeros(flt.n, np.uint64)
        # Clock, GPS and task coordinates are available to all pilots.
        c = flt.course()
        course = np.arctan2(c[:, 0], c[:, 1])
        fly = (kind == f.CRUISE) & (obs[:, 3] > 0.07) & (obs[:, 22] < 0) & (np.abs(a[:, 0]) < 0.65)
        if self.arm in CAMERA:
            limit, period = CAMERA[self.arm]
            fresh = np.flatnonzero(self.age == 0)
            for i in fresh:
                if flt.names[i] is not None:
                    self.rng[i] = (flt.names[i]["seed"] * 743057 + 7021) % (1 << 62)
            # Exactly one decision of latency. A missing frame clears the old one.
            due = np.flatnonzero((self.age % period == 0) & (obs[:, 9] > 0))
            get = self.age % period == 1
            self.frame[get] = self.pending[get]
            if len(due):
                self.pending[due] = expose(
                    due, flt.st, flt.pr, flt.sky, flt.book.W, self.rng, limit
                )
            age = ((self.age - 1) % period + 1) * 10
            delta = visual(self.frame, obs, flt.st, course, a[:, 0], age)
        else:
            ids = np.flatnonzero(fly & (self.age % 3 == 0))
            if len(ids):
                mode = ("forecast", *ORACLES).index(self.arm)
                self.delta[ids] = search(
                    ids,
                    flt.st,
                    flt.pr,
                    flt.sky,
                    flt.book.W,
                    flt.vol,
                    flt.meta,
                    course,
                    a[:, 0],
                    mode,
                )
            self.delta[~fly] = 0.0
            delta = self.delta
        a[fly, 0] += delta[fly]
        self.age += 1
        return kind, a

    def reset(self, ended):
        self.age[ended] = 0
        self.delta[ended] = 0
        self.frame[ended] = 0
        self.pending[ended] = 0


def route(p, arm, seed, kw):
    if arm not in (*CAMERA, "forecast", *ORACLES):
        raise ValueError(arm)
    return Route(p, arm), kw
