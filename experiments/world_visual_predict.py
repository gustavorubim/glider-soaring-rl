"""Air-mass forecast for alternative ground tracks using only delivered cockpit information."""

import math

import numpy as np
import torch
from numba import njit
from torch import nn
from world_visual import OUT

from soaring_rl.world import cockpit
from soaring_rl.world import flight as f

TRACKS = np.arange(-3, 4) * 0.16
DISTANCES = np.arange(1, 9) * 500.0
FORECAST = cockpit.SLICES["forecast"].start
MAP = cockpit.SLICES["map"].start
WIND = cockpit.SLICES["wind"].start
BASE, WIDTH = 14, 23


@njit(cache=True)
def features(ids, obs, st, clouds):
    """Seven tracks, 500 m intervals. Advect the nearest visible cloud to each arrival time."""
    out = np.zeros((len(ids), len(TRACKS), len(DISTANCES), WIDTH), np.float32)
    for row in range(len(ids)):
        i = ids[row]
        o = obs[i]
        u, v = o[WIND] * 8, o[WIND + 1] * 8
        tas = max(18.0, min(55.0, st[i, f.S_TAS]))
        for j in range(len(TRACKS)):
            a = TRACKS[j]
            c, s = math.cos(a), math.sin(a)
            cross = v * c - u * s
            gs = max(12.0, math.sqrt(max(0.0, tas * tas - cross * cross)) + u * c + v * s)
            for k in range(len(DISTANCES)):
                r = DISTANCES[k]
                eta = r / gs
                x, y = r * c - u * eta, r * s - v * eta
                q = out[row, j, k]
                q[0], q[1] = r / 4000, eta / 150
                q[2], q[3], q[4] = o[12], o[19], o[20]
                q[5:10] = o[FORECAST : FORECAST + 5]
                q[10] = o[FORECAST + 7]
                q[11] = o[WIND + 2]
                # Coarse delayed map in the nearest available ray and range.
                ring = 0 if r < 1400 else (1 if r < 2750 else 2)
                ray = round(a * cockpit.RAYS / (2 * math.pi)) % cockpit.RAYS
                q[12], q[13] = o[MAP + ring * cockpit.RAYS + ray], o[-2]
                best = 6.0
                for h in range(clouds.shape[1]):
                    cx, cy, size, growth, elev, age = clouds[i, h]
                    if size <= 0:
                        continue
                    along = ((cx - x) * c + (cy - y) * s) * 0.001
                    lateral = abs((cy - y) * c - (cx - x) * s) * 0.001
                    d = math.hypot(along, lateral)
                    if d < best:
                        best = d
                        q[14], q[15], q[16] = size, growth, elev
                        q[17], q[18], q[19] = age, along, lateral
                        q[20] = math.exp(-0.5 * (d / 0.45) ** 2)
                        q[21] = math.exp(-0.5 * (lateral / 0.18) ** 2)
                        q[22] = 1
    return out


def network():
    return nn.Sequential(
        nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2)
    )


def load(seed, device="cuda"):
    model = network()
    data = torch.load(OUT / f"predict-{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(data["state"])
    return model.to(device).eval()


def eligible(kind, act, obs, clouds):
    return np.flatnonzero(
        (kind == f.CRUISE)
        & (obs[:, 3] > 0.08)
        & (obs[:, 22] < 0)
        & (np.abs(act[:, 0]) < 0.65)
        & (clouds[:, :, 2].max(1) > 0)
    )


@torch.no_grad()
def steer(model, kind, act, clouds, obs, st):
    ids = eligible(kind, act, obs, clouds)
    if not len(ids):
        return
    x = features(ids, obs, st, clouds)
    pred = model(torch.as_tensor(x, device=next(model.parameters()).device))
    # Combine expected mean lift with the chance of a usable climb. Penalize
    # detours and large disagreements with Core, especially on weak evidence.
    value = pred[..., 0] + 1.5 * torch.sigmoid(pred[..., 1])
    benefit = (value.mean(2) + 0.45 * value.amax(2)).cpu().numpy()
    offset = act[ids, 0:1]
    score = benefit - 0.58 * TRACKS**2 - 0.40 * (TRACKS - offset) ** 2
    j = np.argmax(score, axis=1)
    current = np.argmin(abs(TRACKS - offset), axis=1)
    rows = np.arange(len(ids))
    advantage = score[rows, j] - score[rows, current]
    trust = np.clip(advantage * 2.5, 0, 0.85)
    act[ids, 0] += trust * np.clip(TRACKS[j] - offset[:, 0], -0.36, 0.36)
