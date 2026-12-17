"""Maps for the near-term atmosphere model: what it may see, and the hidden answer it learns from.

Inputs per 24 x 24 km square around the glider, 1 km cells, north up:
  0 cloud image, as delivered (6 to 16 minutes old), moved along with the wind measured on board
  1 an earlier cloud image, 10 minutes older
  2 is the image usable
  3 land-cover heating map, an imperfect guess at the true one
  4-5 the glider's own recent netto and where it was measured
  6-11 forecast thermal depth, strength, cloud gap, cloud cover, wind east and north
  12 time of day
The answer: usable climb in each cell at mid depth, now and in 10 minutes. It is the updraft left
after a circling glider's own sink, averaged over the cell, so strong, wide or many thermals all count.
"""

import math

from numba import njit, prange

from . import air
from . import flight as f
from .air import smooth

S, Q = f.S, f.Q
globals().update({"S_" + k.upper(): v for k, v in S.items()})
globals().update({"P_" + k.upper(): v for k, v in Q.items()})
N = 24
D = 1000.0
CHANNELS = 13
TRAIL = 240
SINK = 1.0  # m/s, a typical glider circling
UNIT = 0.3  # scale of the answer in the pilot's map
OPT = dict(cache=True, fastmath=True, error_model="numpy")


@njit(**OPT)
def splat(sky, t, x0, y0, dx, dy, wstar, top, cbase, ref, img, cloud):
    """Add every thermal slot in the square: cloud cover, or peak updraft where `cloud` is false."""
    cell = sky[air.CELL]
    half = 0.5 * N * D + cell
    i0, i1 = math.floor((x0 - dx - half) / cell), math.floor((x0 - dx + half) / cell)
    j0, j1 = math.floor((y0 - dy - half) / cell), math.floor((y0 - dy + half) / cell)
    z = 0.5 * top
    peak = sky[air.KW] * wstar * air.updraft_profile(z, top)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            tx, ty, age, s, rf, _, _ = air.slot(sky, i, j, t, dx, dy)
            if s <= 0.0:
                continue
            x, y = tx + dx - x0, ty + dy - y0
            if cloud:
                # Cloud forms once the thermal reaches condensation and outlives the lift below it.
                amount = smooth((age - 0.22) / 0.2) * (1.0 - 0.5 * smooth((age - 0.85) / 0.15))
                r = sky[air.RADIUS] * top * rf
                amount *= min(1.0, max(0.0, (s - 0.7) / 0.9))
            else:
                amount = smooth(age / 0.18) * (1.0 - smooth((age - 0.72) / 0.28)) * s * peak
                r = sky[air.RADIUS] * top * rf
                # Integral of a round thermal's lift above the glider's sink.
                if amount <= 1.05 * SINK:
                    continue
                amount = 3.1416 * (r / D) ** 2 * (amount - SINK - SINK * math.log(amount / SINK))
            if amount <= 0.002:
                continue
            gx, gy = x / D + 0.5 * N, y / D + 0.5 * N
            e = r / D
            w = e
            if gx < -w or gy < -w or gx > N + w or gy > N + w:
                continue
            for a in range(max(0, math.floor(gx - w)), min(N, math.floor(gx + w) + 1)):
                for b in range(max(0, math.floor(gy - w)), min(N, math.floor(gy + w) + 1)):
                    ox = max(0.0, min(a + 1.0, gx + e) - max(float(a), gx - e))
                    oy = max(0.0, min(b + 1.0, gy + e) - max(float(b), gy - e))
                    if cloud:
                        # Share of the pixel under the cloud.
                        img[b, a] = min(1.0, img[b, a] + amount * ox * oy * 0.8)
                    else:
                        img[b, a] += amount * ox * oy / (4.0 * e * e)


@njit(**OPT)
def recorded_map(sky, vol, meta, shade, t, x0, y0, dx, dy, wstar, top, img, cloud):
    """Same maps for a recorded large-eddy sky."""
    k = int(sky[air.VOL])
    sub = 5
    z = (0.85 if cloud else 0.5) * top
    at = t - 240.0 if cloud else t
    for b in range(N):
        for a in range(N):
            total = 0.0
            for q in range(sub):
                for r in range(sub):
                    x = x0 + (a + (q + 0.5) / sub - 0.5 * N) * D
                    y = y0 + (b + (r + 0.5) / sub - 0.5 * N) * D
                    w = air.recorded(vol, meta, k, x + sky[air.OX], y + sky[air.OY], z, at, dx, dy, wstar / meta[k, 4], top)
                    total += smooth((w - 0.5) / 1.2) if cloud else max(0.0, w - SINK)
            img[b, a] = min(1.0, 1.6 * total / (sub * sub)) if cloud else total / (sub * sub)


@njit(parallel=True, **OPT)
def rasters(due, st, pr, sky, W, vol, meta, trail, rng, out, truth, want_truth, leads):
    """Redraw the maps of the flights listed in `due`. leads: seconds ahead of now for the two true maps."""
    for m in prange(len(due)):
        i = due[m]
        s, p = st[i], pr[i]
        o = out[i]
        o[:] = 0.0
        if s[S_DONE] > 0.5:
            continue
        t, x0, y0 = s[S_T], s[S_GX], s[S_GY]
        day = int(p[P_DAY])
        # The delivered picture: scans every 5 minutes, then processing and download.
        for q in range(2):
            scan = math.floor((t - p[P_DELAY]) / 300.0) * 300.0 - 600.0 * q
            age = t - scan
            if f.rnd(rng, i) < p[P_SAT_DROP] and q == 0:
                break
            slot = S_SCAN_0_X + 2 * (int(scan / 300.0) % f.SCANS)
            dx, dy = s[slot], s[slot + 1]
            # Satellite pixels are placed a few hundred metres off, differently in each scan.
            h = air.key(sky[i, air.SEED], int(scan / 300.0), 77, 3)
            ex, ey = 500.0 * (air.unit(h, 0) + air.unit(h, 1) - 1.0), 500.0 * (air.unit(h, 2) + air.unit(h, 3) - 1.0)
            # Move old pixels downwind with the wind measured on board before showing them.
            fu, fv = s[S_WE], s[S_WN]
            cx, cy = x0 - fu * age + ex, y0 - fv * age + ey
            # Render the scene at acquisition, independent of subsequent weather.
            when = scan + p[P_T_SHIFT]
            zi = f.weather(W, day, 1, f.ZI, cx, cy, when) * p[P_ZMUL]
            lcl = f.weather(W, day, 1, f.LCL, cx, cy, when)
            top = f.ceiling(zi, lcl)
            if zi > lcl:
                wst = f.weather(W, day, 1, f.WST, cx, cy, when) * p[P_WMUL]
                if sky[i, air.KIND] > 0.5:
                    recorded_map(sky[i], vol, meta, 0, scan, cx, cy, dx, dy, wst, top, o[q], True)
                else:
                    splat(sky[i], scan, cx, cy, dx, dy, wst, top, lcl, 0.0, o[q], True)
            # High or layered cloud hides the cumulus.
            veil = max(0.0, f.weather(W, day, 1, f.CLOUD, cx, cy, when) / 100.0 - 0.6) * 2.0
            for b in range(N):
                for a in range(N):
                    c = o[q, b, a]
                    o[q, b, a] = min(1.0, max(0.0, c * (1.0 - veil) + veil * 0.7 + 0.05 * f.gauss(rng, i)))
            o[2] += 0.5
        for b in range(N):
            for a in range(N):
                x = x0 + (a + 0.5 - 0.5 * N) * D
                y = y0 + (b + 0.5 - 0.5 * N) * D
                o[3, b, a] = 0.75 * air.land(sky[i, air.LAND], x, y) + 0.55 * air.land(sky[i, air.LAND] + 500.0, x, y)
        # Own track, carried along with the estimated wind.
        for k in range(TRAIL):
            r = trail[i, k]
            if r[3] < 0.0:
                continue
            age = t - r[3]
            if age > 2400.0:
                continue
            a = int((r[0] + s[S_WE] * age - x0) / D + 0.5 * N)
            b = int((r[1] + s[S_WN] * age - y0) / D + 0.5 * N)
            if 0 <= a < N and 0 <= b < N:
                g = math.exp(-age / 900.0)
                o[4, b, a] += g * r[2] / 3.0
                o[5, b, a] += g
        for b in range(N):
            for a in range(N):
                n = o[5, b, a]
                o[4, b, a] /= 1.0 + n
                o[5, b, a] = n / (1.0 + n)
                if b % 4 == 0 and a % 4 == 0:
                    x = x0 + (a + 2.0 - 0.5 * N) * D
                    y = y0 + (b + 2.0 - 0.5 * N) * D
                    zi = f.weather(W, day, 0, f.ZI, x, y, t)
                    lcl = f.weather(W, day, 0, f.LCL, x, y, t)
                    v = (
                        zi / 2000.0, f.weather(W, day, 0, f.WST, x, y, t) / 3.0, math.tanh((zi - lcl) / 500.0),
                        f.weather(W, day, 0, f.CLOUD, x, y, t) / 100.0, f.weather(W, day, 0, f.U1, x, y, t) / 8.0,
                        f.weather(W, day, 0, f.V1, x, y, t) / 8.0, t / 18000.0 - 1.0,
                    )  # fmt: skip
                    for c in range(7):
                        for bb in range(b, b + 4):
                            for aa in range(a, a + 4):
                                o[6 + c, bb, aa] = v[c]
        if want_truth:
            mu, mv = f.drift(s)
            top = s[S_TOP]
            truth[i] = 0.0
            for q in range(2):
                lead = leads[q]
                tt = t + lead
                dx, dy = s[S_DX] + mu * lead, s[S_DY] + mv * lead
                # The answer follows the estimated drift, like the pilot's use of the map.
                cx, cy = x0 + s[S_WE] * lead, y0 + s[S_WN] * lead
                ww = f.weather(W, day, 1, f.WST, cx, cy, tt + p[P_T_SHIFT]) * p[P_WMUL]
                if sky[i, air.KIND] > 0.5:
                    recorded_map(sky[i], vol, meta, 0, tt, cx, cy, dx, dy, ww, top, truth[i, q], False)
                else:
                    splat(sky[i], tt, cx, cy, dx, dy, ww, top, s[S_CBASE], 0.0, truth[i, q], False)


@njit(parallel=True, **OPT)
def cores(due, st, sky, vol, meta, out):
    """The hidden answer for centring: best circle centre near each glider (east, north, mean lift on the circle)."""
    for m in prange(len(due)):
        i = due[m]
        s = st[i]
        z = s[S_H] - s[S_GND]
        bx, by, best = 0.0, 0.0, -99.0
        for stage in range(2):
            n, step = (4, 80.0) if stage == 0 else (1, 35.0)
            ox, oy = bx, by
            for a in range(-n, n + 1):
                for b in range(-n, n + 1):
                    cx, cy = ox + a * step, oy + b * step
                    w = 0.0
                    for q in range(6):
                        g = 1.0471976 * q
                        w += air.vertical(
                            sky[i], vol, meta, s[S_X] + cx + 90.0 * math.sin(g), s[S_Y] + cy + 90.0 * math.cos(g), z,
                            s[S_T], s[S_DX], s[S_DY], s[S_WST], s[S_TOP],
                        )  # fmt: skip
                    if w / 6 > best:
                        bx, by, best = cx, cy, w / 6
        out[m, 0], out[m, 1], out[m, 2] = s[S_GX] + bx, s[S_GY] + by, best
