"""Fit the fast procedural thermals to large-eddy skies by the statistics a glider feels."""

import json
import math
import sys

import numpy as np
from numba import njit, prange
from scipy.ndimage import maximum_filter
from world_les import library

from soaring_rl.world import air, fleet

DX = 100.0


@njit(parallel=True)
def plane(sky, z, t, wstar, top, n, ox):
    out = np.zeros((n, n))
    for j in prange(n):
        for i in range(n):
            out[j, i] = air.thermals(sky, ox + i * DX, j * DX, z, t, 0.0, 0.0, wstar, top)
    return out


def circle_mean(w, r=120.0):
    """Lift averaged over the disc a circling glider covers."""
    y, x = np.mgrid[-2:3, -2:3] * DX
    k = np.clip((r + 50 - np.hypot(x, y)) / 100, 0, 1)
    f = np.fft.rfft2(w)
    pad = np.zeros(w.shape)
    pad[:5, :5] = k / k.sum()
    pad = np.roll(pad, (-2, -2), (0, 1))
    return np.fft.irfft2(f * np.fft.rfft2(pad), w.shape)


def stats(frames, wstar, zi, dt):
    """frames: several planes of w over time in the drifting frame."""
    c = np.stack([circle_mean(w) / wstar for w in frames])
    area = (frames[0].size * DX * DX) / zi**2
    out = {}
    for th in (0.5, 1.0, 1.5):
        out[f"area{th}"] = float((c > th).mean())
    size = max(3, int(round(0.45 * zi / DX)) | 1)
    peaks = [(q == maximum_filter(q, size, mode="wrap")) for q in c]
    for th in (0.6, 1.0, 1.4):
        out[f"peaks{th}"] = float(np.mean([(p & (q > th)).sum() for p, q in zip(peaks, c, strict=True)]) / area)
    # Width: how lift falls away from a strong peak.
    fall = []
    for q, p in zip(c[:: max(1, len(c) // 6)], peaks[:: max(1, len(c) // 6)], strict=True):
        ys, xs = np.nonzero(p & (q > 0.9))
        n = len(q)
        for y, x in zip(ys[:60], xs[:60], strict=True):
            ring = [np.mean([q[int(round(y + r * math.sin(a))) % n, int(round(x + r * math.cos(a))) % n] for a in np.arange(8) * math.pi / 4]) for r in (2, 4, 7)]
            fall.append(np.array(ring) / q[y, x])
    for r, v in zip(("near", "mid", "far"), np.mean(fall, 0) if fall else (1, 1, 1), strict=True):
        out["fall_" + r] = float(v)
    # Persistence: how much lift is left at a strong peak some minutes later.
    for lag in (300, 600):
        s = int(lag / dt)
        v = [q2[p & (q > 0.9)].mean() / q[p & (q > 0.9)].mean() for q, p, q2 in zip(c[:-s], peaks[:-s], c[s:], strict=True) if (p & (q > 0.9)).any()]
        out[f"keep{lag}"] = float(np.mean(v)) if v else 0.0
    return out


def observed(limit=None):
    vol, meta = library("train", limit)
    rows = []
    for v, m in zip(vol, meta, strict=True):
        r = {}
        for q in (0.3, 0.5, 0.75):
            k = int(q * m[3] / m[1])
            r[q] = stats(v[::2, k] / 1000.0, m[4], m[3], 60.0)
        rows.append((m, r))
    return rows


def simulated(tune, wstar, zi, seeds=2):
    out = {q: [] for q in (0.3, 0.5, 0.75)}
    for s in range(seeds):
        k = np.zeros(len(air.SKY))
        k[[air.SEED, air.CELL, air.PERIOD, air.ACTIVE, air.KW, air.RADIUS, air.ZREF, air.CORE2, air.SUN, air.LAND, air.SWAVE, air.STAY]] = (
            s + 5, tune["cell"] * zi, tune["period"] * zi / wstar, tune["active"], tune["kw"], tune["radius"], zi / 2, tune["core2"], tune["sun"], 3, 2.7 * zi, tune["stay"],
        )  # fmt: skip
        for q in out:
            w = np.stack([plane(k, q * zi, 60.0 * t + 9e4, wstar, zi, 256, 3e5 * s) for t in range(0, 22)])
            out[q].append(stats(w, wstar, zi, 60.0))
    return {q: {n: float(np.mean([r[n] for r in v])) for n in v[0]} for q, v in out.items()}


SCALE = dict(area=0.35, peaks=0.35, fall=0.12, keep=0.12)


def misfit(a, b):
    e = 0.0
    for q in a:
        for n in a[q]:
            kind = n[:4] if n[:4] in ("area", "fall", "keep") else "peaks"
            d = (math.log((a[q][n] + 0.003) / (b[q][n] + 0.003)) if kind in ("area", "peaks") else a[q][n] - b[q][n]) / SCALE[kind]
            e += min(d * d, 25.0)
    return e


if __name__ == "__main__":
    rows = observed()
    goal = {q: {n: float(np.mean([r[q][n] for _, r in rows])) for n in rows[0][1][q]} for q in (0.3, 0.5, 0.75)}
    print("large-eddy", json.dumps({q: {n: round(v, 3) for n, v in r.items()} for q, r in goal.items()}))
    rng = np.random.default_rng(1)
    lo = dict(cell=0.4, period=0.8, active=0.35, kw=1.0, radius=0.08, core2=0.0, sun=0.0, stay=0.0)
    hi = dict(cell=1.3, period=3.5, active=1.0, kw=3.0, radius=0.24, core2=0.8, sun=0.5, stay=0.9)
    best = (1e9, None)
    for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
        if it < 120 or best[1] is None:
            t = {n: float(rng.uniform(lo[n], hi[n])) for n in lo}
        else:
            t = {n: float(np.clip(best[1][n] + rng.normal() * 0.08 * (hi[n] - lo[n]), lo[n], hi[n])) for n in lo}
        t["sun"] = 0.2
        r = simulated(t, 2.2, 1400.0, 1)
        e = misfit(r, goal)
        if e < best[0]:
            best = (e, t, r)
    print("misfit", round(best[0], 1), {n: round(v, 3) for n, v in best[1].items()})
    print("fast model", json.dumps({q: {n: round(v, 3) for n, v in r.items()} for q, r in best[2].items()}))
    out = fleet.ROOT / "docs/world"
    out.mkdir(parents=True, exist_ok=True)
    (out / "thermal-fit.json").write_text(json.dumps(dict(large_eddy=goal, fast=best[2], tune=best[1], misfit=best[0], skies=len(rows)), indent=1))
