"""Cumulus cues: a coarse, noisy picture of where the thermals are, as a pilot reads it from the sky.

A pilot does not know where the thermals are. They see clouds, and a cloud says roughly where a
thermal may be and roughly how good it looks. ``make_cues`` turns the simulator's thermal field into
such a picture: most thermals get a cue placed a few hundred metres off the true core, with a
strength guess that can be badly wrong; some thermals have no cloud at all, and some clouds have no
thermal under them. ``cloud_map`` then rasterises the cues near the glider onto a small grid in the
glider's own frame: each cell holds the best-looking cloud near it, so the map reads "there is a
good-looking cloud about over there" whether the sky is nearly empty or full of cumulus.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

P_DETECT = 0.7          # chance that a thermal has a visible cloud
JITTER_M = 400.0        # cloud position error (std, metres, per axis)
STRENGTH_SIGMA = 0.5    # strength guess = true strength x lognormal(0, sigma)
FALSE_FRAC = 0.3        # dead clouds, as a fraction of the thermal count

GRID = 7                # cells per side
CELL_M = 1500.0         # cell size
FWD0_M = -1500.0        # centre of the rearmost row (forward axis), metres
KERNEL_M = 600.0        # how far a cue reaches into neighbouring cells (Gaussian std)
SCALE = 2.0             # cell value = tanh(max over cues of strength x kernel / SCALE)
N_MAP = GRID * GRID


@dataclass
class Cues:
    x: np.ndarray
    y: np.ndarray
    s: np.ndarray        # guessed strength, m/s
    real: np.ndarray     # True if a thermal is under the cloud (never shown to the agent)


def make_cues(field, rng: np.random.Generator, p_detect=P_DETECT, jitter=JITTER_M,
              strength_sigma=STRENGTH_SIGMA, false_frac=FALSE_FRAC, reference_strengths=None) -> Cues:
    tx, ty, ts = field._thermal_x, field._thermal_y, field._thermal_strength
    if reference_strengths is not None:
        ts = reference_strengths
    n = len(tx)
    keep = rng.random(n) < p_detect
    k = int(keep.sum())
    x = tx[keep] + rng.normal(0.0, jitter, k)
    y = ty[keep] + rng.normal(0.0, jitter, k)
    s = ts[keep] * rng.lognormal(0.0, strength_sigma, k)
    nf = int(rng.poisson(false_frac * n)) if n else 0
    x0, y0, x1, y1 = field.bounds
    fx, fy = rng.uniform(x0, x1, nf), rng.uniform(y0, y1, nf)
    fs = np.clip(rng.lognormal(np.log(field.STRENGTH_MEAN), 0.4, nf), field.STRENGTH_MIN, field.STRENGTH_MAX)
    fs = fs * rng.lognormal(0.0, strength_sigma, nf)
    return Cues(np.concatenate([x, fx]), np.concatenate([y, fy]), np.concatenate([s, fs]),
                np.concatenate([np.ones(k, bool), np.zeros(nf, bool)]))


_L = (np.arange(GRID) - (GRID - 1) / 2) * CELL_M          # lateral cell centres (right positive)
_F = FWD0_M + np.arange(GRID) * CELL_M                     # forward cell centres
_LAT_REACH = abs(_L).max() + 3 * KERNEL_M
_REACH = np.hypot(_LAT_REACH, max(abs(_F[0]), abs(_F[-1])) + 3 * KERNEL_M)


def cloud_map(cues: Cues, x: float, y: float, heading: float, wrap=None) -> np.ndarray:
    """GRID x GRID map in the glider's frame (rows: forward from behind to ahead; cols: left to right),
    flattened row-major, values in [0, 1). wrap=(x0, y0, x1, y1) for a field that wraps round."""
    dx, dy = cues.x - x, cues.y - y
    if wrap is not None:
        w, h = wrap[2] - wrap[0], wrap[3] - wrap[1]
        dx, dy = (dx + w / 2) % w - w / 2, (dy + h / 2) % h - h / 2
    m = (np.abs(dx) < _REACH) & (np.abs(dy) < _REACH)
    if not m.any():
        return np.zeros(N_MAP, np.float32)
    dx, dy, s = dx[m], dy[m], cues.s[m]
    sh, ch = np.sin(heading), np.cos(heading)
    fwd, right = dx * sh + dy * ch, dx * ch - dy * sh
    m = (np.abs(right) < _LAT_REACH) & (fwd > _F[0] - 3 * KERNEL_M) & (fwd < _F[-1] + 3 * KERNEL_M)
    if not m.any():
        return np.zeros(N_MAP, np.float32)
    fwd, right, s = fwd[m], right[m], s[m]
    wf = np.exp(-(fwd[None, :] - _F[:, None]) ** 2 / (2 * KERNEL_M ** 2)) * s[None, :]   # (GRID, k)
    wl = np.exp(-(right[None, :] - _L[:, None]) ** 2 / (2 * KERNEL_M ** 2))                # (GRID, k)
    v = (wf[:, None, :] * wl[None, :, :]).max(axis=2)                                     # (fwd, lat)
    return np.tanh(v / SCALE).astype(np.float32).ravel()
