"""Training-only labels. Never imported by the deployed student or centre chooser."""

import copy
import math
import time

import numpy as np
import torch
import world_sense as W
from numba import njit, prange
from world_les import library
from world_sense_study import MIX
from world_thermal import OUT, SEEDS, parent, settings

from soaring_rl.world import air, fleet
from soaring_rl.world import flight as f

RADII = (65.0, 95.0, 130.0, 170.0)
S = f.S
STEPS = 24


@njit(cache=True, parallel=True)
def rings(idx, st, sky, vol, meta, out):
    """Net sink is charged later, according to the declared polar, speed and bank."""
    for j in prange(len(idx)):
        i = idx[j]
        s = st[i]
        for k in range(9):
            x = s[f.S_EX] + 55 * (k // 3 - 1)
            y = s[f.S_EY] + 55 * (k % 3 - 1)
            for r in range(4):
                acc = 0.0
                for h in range(8):
                    t = h * math.pi / 4
                    acc += air.vertical(
                        sky[i],
                        vol,
                        meta,
                        x + RADII[r] * math.cos(t),
                        y + RADII[r] * math.sin(t),
                        s[f.S_H] - s[f.S_GND],
                        s[f.S_T],
                        s[f.S_DX],
                        s[f.S_DY],
                        s[f.S_WST],
                        s[f.S_TOP],
                    )
                out[j, k, r] = acc / 8


def fork(src, ids):
    """Copy mutable flight state, instruments, centre history and both RNGs. Share read-only volumes."""
    child = copy.copy(src)
    child.n, child.queue = len(ids), []
    child.names = [src.names[i] for i in ids]
    for k in (
        "st pr sky wx wy climbs trail rng feed_rng obs rew maps truth lift lift_at log ended"
    ).split():
        setattr(child, k, getattr(src, k)[ids].copy())
    child.centre = copy.copy(src.centre)
    child.centre.ctx = tuple(v[torch.as_tensor(ids, device=v.device)] for v in src.centre.ctx)
    return child


def progress(a):
    k = a.st[:, S["idx"]].astype(int)
    return np.hypot(
        a.wx[np.arange(a.n), k] - a.st[:, S["x"]], a.wy[np.arange(a.n), k] - a.st[:, S["y"]]
    )


def intervene(t, option, mode, kind, act):
    # 0 = Core, 1 = exit, 2/3 = 30/60 seconds then exit, 4 = use finder without offset, 5 = tighter.
    leave = ((option == 1) & (t == 0)) | ((option == 2) & (t == 3)) | ((option == 3) & (t == 6))
    stay = ((option >= 2) & (t < 3)) | ((option == 3) & (t < 6))
    kind[leave] = f.CRUISE
    kind[stay] = mode[stay]
    act[stay & (option == 4), 3:] = 0.0
    m = stay & (option == 5)
    act[m, 2] = np.minimum(0.95, act[m, 2] + 0.12)


def future(src, pilot, turn, other):
    # First block is ordinary Core (including the non-turning examples).
    ids = np.concatenate([turn, other, *([turn] * 5)])
    n, m = len(turn), len(turn) + len(other)
    a = fork(src, ids)
    option = np.r_[np.zeros(m, int), np.repeat(np.arange(1, 6), n)]
    start = a.st.copy()
    mode = start[:, S["mode"]].astype(int)
    z = start[:, S["h"]]
    low = z.copy()
    best = np.zeros(a.n)
    window = np.zeros((a.n, 3))
    initial = progress(a)
    arrived = np.zeros(a.n, bool)
    near = initial.copy()
    worst = start[:, S["h"]] - start[:, S["gnd"]]
    for t in range(STEPS):
        kind, act = pilot(a.observe(), a)
        intervene(t, option, mode, kind, act)
        a.step(kind, act)
        s = a.st
        arrived |= (s[:, S["idx"]] > start[:, S["idx"]]) | (s[:, S["outcome"]] == f.FINISHED)
        near = np.where(arrived, 0, progress(a))
        low = np.minimum(low, s[:, S["h"]])
        worst = np.minimum(worst, s[:, S["h"]] - s[:, S["gnd"]])
        window[:, t % 3] = s[:, S["w_air"]]
        if t >= 2:
            best = np.maximum(best, window.mean(1))
        a.finish()
    success = s[:, S["outcome"]] == f.FINISHED
    failed = (s[:, S["done"]] > 0) & ~success
    # Convert progress into metres of glide energy. Use full remaining route across turnpoints.
    distance = (src.obs[ids, 7] - a.observe()[:, 7]) * 100000
    distance[failed] = 0
    value = distance / 32 + (s[:, S["h"]] - z) * np.clip(
        (1450 - z + start[:, S["gnd"]]) / 900, 0.35, 1.4
    )
    value += 400 * success - 600 * failed - 2 * np.maximum(0, 350 - worst)
    v = np.column_stack([value[:n], value[m:].reshape(5, n).T])
    # One training target per observation. Value of waiting has a separate validity flag.
    y = np.stack(
        [
            best > 1.6,
            best / 3,
            (z - low) / 300,
            arrived,
            np.clip((initial - near) / 6000, -1, 1),
            np.zeros(a.n),
        ],
        1,
    )[:m]
    y[:n, -1] = (v[:, 2] - v[:, 1]) / 100
    return y.astype("f"), v.astype("f")


@torch.no_grad()
def stream(seed, volumes):
    from world_thermal_geometry import features

    t0 = time.monotonic()
    rng = np.random.default_rng(seed + 123)
    pilot = W.Flyer(W.load(parent(seed))[0])
    a = W.Air(
        1024,
        seed=5_000_000_000 + seed * 10_000_000,
        split="train",
        shift=MIX,
        reward=dict(fleet.REWARD),
        les=0.25,
        volumes=volumes,
        **settings(),
    )
    hist, labels, records, targets, values, mask, les = [], [], [], [], [], [], []
    for t in range(640):
        obs = a.observe()
        turning = (obs[:, 26] + obs[:, 27] > 0.5) & (obs[:, 29] >= 0.2)
        if t >= 40 and t % 4 == 0:
            idx = np.flatnonzero(turning)
            if len(idx):
                idx = rng.choice(idx, min(len(idx), 160), replace=False)
                out = np.zeros((len(idx), 9, 4), "f")
                rings(idx, a.st, a.sky, a.vol, a.meta, out)
                hist.append(features(a, idx).cpu().numpy())
                labels.append(out)
                les.append(a.sky[idx, air.KIND])
        if t >= 40 and t % 20 == 0:

            def choose(ids):
                return rng.choice(ids, min(len(ids), 224), replace=False)

            ids = choose(np.flatnonzero(turning))
            other = choose(np.flatnonzero(~turning))
            if len(ids):
                y, v = future(a, pilot, ids, other)
                records.append(obs[np.r_[ids, other]])
                targets.append(y)
                mask.append(np.arange(len(y)) < len(ids))
                values.append(v)
        a.step(*pilot(obs, a))
        a.finish()
        if t % 160 == 159:
            print(seed, t + 1, round(time.monotonic() - t0), flush=True)
    data = dict(
        hist=hist, labels=labels, obs=records, targets=targets, turn=mask, values=values, les=les
    )
    np.savez(OUT / f"training-{seed}.npz", **{k: np.concatenate(v) for k, v in data.items()})


if __name__ == "__main__":
    torch.set_num_threads(1)
    vols = library("train", limit=6)
    for seed in SEEDS:
        if not (OUT / f"training-{seed}.npz").exists():
            stream(seed, vols)
