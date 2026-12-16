"""The hidden sky: procedural thermals on real forecast days, or recorded large-eddy fields.

Nothing here may be read by a pilot. Pilots only get what cockpit.py and feeds.py derive from it.

Thermals live on a jittered grid that drifts with the mean wind. Each slot hosts a sequence of
thermals, each born over a new spot, growing, maturing and dying from the ground up. The grid is
evaluated on demand from a hash, so one sky covers the whole region without storing it.
"""

import math

import numpy as np
from numba import njit

J = dict(cache=True, fastmath=True, error_model="numpy")

# Per-flight weather constants, column indices into `sky`.
SKY = (
    "seed", "cell", "period", "active", "kw", "radius", "street", "street_dir", "street_wave",
    "street_phase", "land", "stay", "zi_ref", "drift_u", "drift_v", "shear_u", "shear_v", "kind",
    "volume", "offset_x", "offset_y", "core2", "sun",
)  # fmt: skip
K = {k: i for i, k in enumerate(SKY)}
SEED, CELL, PERIOD, ACTIVE, KW, RADIUS, STREET, SDIR, SWAVE, SPHASE, LAND, STAY, ZREF, DU, DV, SU, SV, KIND, VOL, OX, OY, CORE2, SUN = range(len(SKY))
WANDER = 0.5
RING = 0.55  # share of a thermal's updraft returned by its own sink ring


@njit(inline="always", **J)
def mix(a):
    a = np.uint64(a)
    a ^= a >> np.uint64(30)
    a *= np.uint64(0xBF58476D1CE4E5B9)
    a ^= a >> np.uint64(27)
    a *= np.uint64(0x94D049BB133111EB)
    return a ^ (a >> np.uint64(31))


@njit(inline="always", **J)
def key(seed, i, j, n):
    a = np.uint64(np.int64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    a ^= np.uint64(np.int64(i) + 1000003) * np.uint64(0xC2B2AE3D27D4EB4F)
    a = mix(a)
    a ^= np.uint64(np.int64(j) + 1000003) * np.uint64(0x165667B19E3779F9)
    return mix(a + np.uint64(np.int64(n) + 1000003) * np.uint64(0xD6E8FEB86659FD93))


@njit(inline="always", **J)
def unit(h, k):
    """Uniform in [0, 1) from 16 bits of a hash."""
    return float((h >> np.uint64(16 * k)) & np.uint64(0xFFFF)) / 65536.0


@njit(inline="always", **J)
def bell(u, v):
    """Cheap, bounded, roughly normal deviate from two uniforms."""
    return 1.7 * ((u + v) - 1.0) * (1.0 + 0.5 * abs(u - v) * 2.0)


@njit(inline="always", **J)
def smooth(x):
    x = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
    return x * x * (3.0 - 2.0 * x)


@njit(**J)
def land(seed, x, y):
    """Surface heating pattern in about [-1, 1]: fields, woods and wet ground 2 to 8 km across."""
    out = 0.0
    for scale, amp, s in ((7000.0, 0.6, 11), (2600.0, 0.4, 12)):
        u, v = x / scale, y / scale
        i, j = math.floor(u), math.floor(v)
        a, b = smooth(u - i), smooth(v - j)
        g = 0.0
        for di in range(2):
            for dj in range(2):
                c = 2.0 * unit(key(seed + s, i + di, j + dj, 0), 0) - 1.0
                g += c * (a if di else 1.0 - a) * (b if dj else 1.0 - b)
        out += amp * g
    return 1.5 * out


@njit(inline="always", **J)
def updraft_profile(z, top):
    q = z / top
    if q <= 0.0 or q >= 0.97:
        return 0.0
    fade = smooth((0.97 - q) / 0.12)
    return 1.35 * q ** (1.0 / 3.0) * (1.0 - 0.75 * q) * fade


@njit(inline="always", **J)
def slot(sky, i, j, t, dx, dy, px=0.0, py=0.0, far=1e9):
    """One thermal slot: centre in the drifting frame, age, strength factor, size factor, phase."""
    seed = sky[SEED]
    h0 = key(seed, i, j, -7)
    period = sky[PERIOD] * (0.75 + 0.5 * unit(h0, 1))
    clock = t / period + unit(h0, 0)
    n = math.floor(clock)
    age = clock - n
    h = key(seed, i, j, n)
    h2 = mix(h)
    cell = sky[CELL]
    # New thermals tend to rise where the last one did, so part of the draw is kept for longer.
    old = key(seed, i, j, -1000 - math.floor(clock / 4.0))
    keep = unit(h2, 2) < sky[STAY]
    hp = old if keep else h
    x = (i + 0.08 + 0.84 * unit(hp, 0) + 0.06 * (unit(h, 0) - 0.5)) * cell
    y = (j + 0.08 + 0.84 * unit(hp, 1) + 0.06 * (unit(h, 1) - 0.5)) * cell
    # The core wanders by a fraction of its radius while it lives.
    sway = WANDER * sky[RADIUS] * 2.0 * sky[ZREF]
    g = age * period / 1100.0 + unit(h2, 3)
    x += sway * math.sin(6.2832 * g)
    y += sway * math.cos(6.2832 * 0.8 * g)
    # Skip the costly part for empty slots and thermals out of reach.
    if (unit(mix(old), 0) if keep else unit(h2, 0)) > sky[ACTIVE] or abs(x - px) > far or abs(y - py) > far:
        return x, y, age, 0.0, 1.0, 0.0, 0.0
    # Where on the ground was it born?
    back = age * period
    g = land(sky[LAND], x + dx - sky[DU] * back, y + dy - sky[DV] * back)
    s = math.exp(0.42 * bell(unit(hp, 2), unit(h, 3)) + sky[SUN] * g)
    if sky[STREET] > 0.0:
        across = -x * math.sin(sky[SDIR]) + y * math.cos(sky[SDIR])
        s *= 1.0 + sky[STREET] * math.cos(2 * math.pi * across / sky[SWAVE] + sky[SPHASE])
    return x, y, age, s, 0.75 + 0.5 * unit(h2, 1), unit(h, 3), unit(h2, 3)


@njit(**J)
def thermals(sky, x, y, z, t, dx, dy, wstar, top):
    """Vertical air speed from thermals and their compensating sink (m/s)."""
    if z <= 1.0 or z > 1.25 * top or wstar <= 0.05:
        return 0.0
    q = z / top
    prof = updraft_profile(z, top)
    cell = sky[CELL]
    # Thermals lean with the shear as they rise.
    rise = max(1.0, 0.7 * wstar)
    lean = z * (z - sky[ZREF]) * 0.5 / rise
    lx, ly = sky[SU] * lean, sky[SV] * lean
    m = math.hypot(lx, ly)
    if m > 0.4 * cell:
        lx, ly = lx * 0.4 * cell / m, ly * 0.4 * cell / m
    ax, ay = x - dx - lx, y - dy - ly
    size = sky[RADIUS] * top * (0.55 + 0.45 * min(1.0, q / 0.35) ** 0.5)
    peak = sky[KW] * wstar
    w = 0.0
    far = 2.45 * 1.25 * size
    for i in range(math.floor((ax - far) / cell - 0.95), math.floor((ax + far) / cell - 0.05) + 1):
        for j in range(math.floor((ay - far) / cell - 0.95), math.floor((ay + far) / cell - 0.05) + 1):
            tx, ty, age, s, rf, ph, c2 = slot(sky, i, j, t, dx, dy, ax, ay, far)
            if s <= 0.0:
                continue
            r = size * rf
            ex, ey = ax - tx, ay - ty
            d2 = ex * ex + ey * ey
            if d2 > 6.0 * r * r:
                continue
            life = smooth(age / 0.18) * (1.0 - smooth((age - 0.72) / 0.28))
            # An old thermal loses its feed from the ground and lifts off.
            foot = max(0.0, age - 0.55) / 0.45 * 0.6
            life *= smooth((q - foot) / 0.08 + 1.0) if foot > 0.0 else 1.0
            if life <= 0.0:
                continue
            # Slightly oval, with an optional second core.
            a = 2 * math.pi * ph
            u, v = ex * math.cos(a) + ey * math.sin(a), -ex * math.sin(a) + ey * math.cos(a)
            p = (u * u * 1.35 + v * v * 0.75) / (r * r)
            f = math.exp(-p) * (1.0 - RING * p)
            if c2 < sky[CORE2]:
                u2, v2 = (u - 1.1 * r) / (0.65 * r), v / (0.65 * r)
                f += 0.6 * math.exp(-(u2 * u2 + v2 * v2))
            w += s * life * f
    w *= peak * prof
    # The air between thermals sinks to balance the rest of the updraft.
    share = math.pi * (size * 1.04) ** 2 / (cell * cell)
    w -= peak * prof * share * ((1.0 - RING) + 0.25 * sky[CORE2]) * sky[ACTIVE] * 0.77
    return w


@njit(inline="always", **J)
def wrap(a, n):
    a = a % n
    return a + n if a < 0 else a


@njit(**J)
def recorded(vol, meta, k, x, y, z, t, dx, dy, scale, top):
    """Trilinear sample of a recorded large-eddy run. It repeats sideways and drifts with the wind."""
    cell, dz, dt, depth = meta[k, 0], meta[k, 1], meta[k, 2], meta[k, 3]
    nt, nz, ny, nx = vol.shape[1:]
    u, v = (x - dx) / cell, (y - dy) / cell
    # Stretch the recorded depth to today's thermal depth.
    c = z / top * depth / dz - 0.5
    q = t / dt
    if c < -0.5 or c >= nz - 1:
        return 0.0
    c = max(c, 0.0)
    # Play forwards then backwards so long flights never see a jump.
    period = 2 * (nt - 1)
    q = q % period
    if q > nt - 1:
        q = period - q
    iu, iv, ic, iq = math.floor(u), math.floor(v), int(c), int(q)
    iq = min(iq, nt - 2)
    fu, fv, fc, fq = u - iu, v - iv, c - ic, q - iq
    out = 0.0
    for a in range(2):
        for b in range(2):
            wq = (fq if a else 1 - fq) * (fc if b else 1 - fc)
            for d in range(2):
                yy = int(wrap(iv + d, ny))
                wy = wq * (fv if d else 1 - fv)
                for e in range(2):
                    xx = int(wrap(iu + e, nx))
                    out += wy * (fu if e else 1 - fu) * vol[k, iq + a, ic + b, yy, xx]
    return out * 0.001 * scale


@njit(**J)
def vertical(sky, vol, meta, x, y, z, t, dx, dy, wstar, top):
    if sky[KIND] > 0.5:
        k = int(sky[VOL])
        return recorded(vol, meta, k, x + sky[OX], y + sky[OY], z, t, dx, dy, wstar / meta[k, 4], top)
    return thermals(sky, x, y, z, t, dx, dy, wstar, top)
