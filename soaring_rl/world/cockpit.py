"""What the pilot is shown: cockpit/2. Instruments, notebook, forecast, landing fields and lift map.

`observe` reads the instrument half of the flight state, the pilot's declared glider, the forecast
run and the estimated lift map. `tests/test_world.py` scrambles every hidden column to prove it.
"""

import math

import numpy as np
from numba import njit, prange

from . import flight as f
from .flight import *  # noqa: F403
from .flight import Q, S, weather
from .gliders import best_glide, coefficients, density, sink

globals().update({"S_" + k.upper(): v for k, v in S.items()})
globals().update({"P_" + k.upper(): v for k, v in Q.items()})

G_MAP = 24  # lift map cells per side
D_MAP = 1000.0  # metres per cell
RAYS = 16
RANGES = np.array([0.8, 2.0, 3.5, 5.5, 8.0, 11.0]) * 1000

GROUPS = {
    "task": (
        "wp_sin wp_cos wp_near wp_far next_sin next_cos leg_next to_go turnpoints time_left "
        "need_time elapsed".split()
    ),
    "flight": (
        "agl alt_goal ias speed_ratio bank te netto net10 net30 te30 margin0 margin1 margin2 margin4".split()
    ),
    "circle": (
        "is_left is_right is_land mode_time turn_avg gain core_w core_r core_ahead core_right core_dist "
        "core_sure height_frac".split()
    ),
    "wind": "along cross speed wind_sure track_head".split(),
    "glider": "ld v_best min_sink_w sink_fast loading v_top".split(),
    "memory": (
        [f"climb{k}_{n}" for k in range(f.CLIMBS) for n in ("ahead", "right", "near", "rate", "age", "top", "known")]
        + ["since", "best_climb", "n_climb"]
    ),
    "forecast": (
        "zi wst lcl_gap top cloud wind_up_along wind_up_cross heat1_wst heat1_top heat2_wst heat2_top "
        "heat3_wst wp_wst wp_top hours_left hour season ".split()
    ),
    "fields": [f"field{k}_{n}" for k in range(3) for n in ("ahead", "right", "near", "arrive")],
    "map": [f"lift_{r}_{k}" for r in range(len(RANGES)) for k in range(RAYS)] + ["map_age", "lift_here"],
}
NAMES = [n for v in GROUPS.values() for n in v]
WIDTH = len(NAMES)
SLICES = {}
_i = 0
for _k, _v in GROUPS.items():
    SLICES[_k] = slice(_i, _i + len(_v))
    _i += len(_v)


@njit(cache=True, fastmath=True, error_model="numpy", inline="always")
def near(d):
    return 1.0 / (1.0 + d / 3000.0)


@njit(cache=True, fastmath=True, error_model="numpy")
def sample_map(m, x, y):
    """Bilinear lift-map value at metres east and north of the map centre. Outside is the edge value."""
    n = m.shape[-1]
    u = min(max(x / D_MAP + 0.5 * n - 0.5, 0.0), n - 1.001)
    v = min(max(y / D_MAP + 0.5 * n - 0.5, 0.0), n - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return (1 - b) * ((1 - a) * m[j, i] + a * m[j, i + 1]) + b * ((1 - a) * m[j + 1, i] + a * m[j + 1, i + 1])


@njit(parallel=True, cache=True, fastmath=True, error_model="numpy")
def observe(st, pr, climbs, wx, wy, W, lift, lift_at, season, out):
    """Write one row of inputs per flight. lift: (n, horizons, cells, cells). lift_at: east, north, time."""
    for i in prange(len(st)):
        s, p, o = st[i], pr[i], out[i]
        if s[S_DONE] > 0.5:
            o[:] = 0.0
            continue
        k, n = int(s[S_IDX]), int(p[P_N_WP])
        x, y, h, hdg = s[S_GX], s[S_GY], s[S_GH], s[S_HDG]
        # Directions are relative to the line to the next point, so they don't spin while circling.
        dx, dy = wx[i, k] - x, wy[i, k] - y
        d = math.hypot(dx, dy) + 1e-6
        ax, ay = dx / d, dy / d
        c = 0

        def ahead(u, v):
            return u * ax + v * ay

        def right(u, v):
            return u * ay - v * ax

        total, need1 = f.to_go(s, p, wx[i], wy[i], k, 1.0)
        rel = f.angle(math.atan2(dx, dy) - hdg)
        left = p[P_LIMIT] - (s[S_T] - p[P_T0])
        o[c], o[c + 1], o[c + 2], o[c + 3] = math.sin(rel), math.cos(rel), near(d), d / 50000.0
        if k + 1 < n:
            ex, ey = wx[i, k + 1] - wx[i, k], wy[i, k + 1] - wy[i, k]
            e = math.hypot(ex, ey) + 1e-6
            o[c + 4], o[c + 5], o[c + 6] = right(ex, ey) / e, ahead(ex, ey) / e, e / 50000.0
        else:
            o[c + 4], o[c + 5], o[c + 6] = 0.0, 0.0, 0.0
        o[c + 7] = total / 100000.0
        o[c + 8] = (n - 1 - k) / 2.0
        o[c + 9] = left / 7200.0
        o[c + 10] = min(total / 20.0 / max(left, 300.0), 3.0)
        o[c + 11] = (s[S_T] - p[P_T0]) / 7200.0
        c += 12
        agl = h - s[S_AGL_GND]
        base = h - p[P_GOAL] - 300.0
        o[c], o[c + 1] = agl / 1000.0, (h - p[P_GOAL]) / 1000.0
        o[c + 2] = s[S_IAS] / 30.0 - 1.0
        rho = density(h)
        a, b = coefficients(p[P_AREA], p[P_D_MASS], p[P_D_CD0], p[P_D_K], rho)
        vb = best_glide(a, b)
        o[c + 3] = s[S_TAS] / vb - 1.0
        o[c + 4] = s[S_BANK]
        o[c + 5], o[c + 6], o[c + 7], o[c + 8], o[c + 9] = (
            s[S_TE] / 3, s[S_NETTO] / 3, s[S_NET10] / 3, s[S_NET30] / 3, s[S_TE30] / 3,
        )
        o[c + 10] = math.tanh((base - f.to_go(s, p, wx[i], wy[i], k, 0.0)[1]) / 800.0)
        o[c + 11] = math.tanh((base - need1) / 800.0)
        o[c + 12] = math.tanh((base - f.to_go(s, p, wx[i], wy[i], k, 2.0)[1]) / 800.0)
        o[c + 13] = math.tanh((base - f.to_go(s, p, wx[i], wy[i], k, 4.0)[1]) / 800.0)
        c += 14
        day = int(p[P_DAY])
        t = s[S_T]
        zi = weather(W, day, 0, f.ZI, x, y, t)
        lcl = weather(W, day, 0, f.LCL, x, y, t)
        wst = weather(W, day, 0, f.WST, x, y, t)
        top = f.ceiling(zi, lcl)
        m = int(s[S_MODE])
        circling = m == f.LEFT or m == f.RIGHT
        o[c], o[c + 1], o[c + 2] = 1.0 * (m == f.LEFT), 1.0 * (m == f.RIGHT), 1.0 * (m == f.LAND)
        o[c + 3] = min(s[S_MODE_T], 600.0) / 300.0
        if circling:
            o[c + 4] = s[S_TURN_AVG] / 3
            o[c + 5] = (h - s[S_MODE_H]) / 500.0
            o[c + 6], o[c + 7] = s[S_EW] / 3, s[S_ER] / 200.0
            u, v = s[S_EX] - x, s[S_EY] - y
            sh, ch = math.sin(hdg), math.cos(hdg)
            o[c + 8], o[c + 9] = (u * sh + v * ch) / 200.0, (u * ch - v * sh) / 200.0
            o[c + 10] = math.hypot(u, v) / 200.0
            o[c + 11] = 60.0 / math.sqrt(s[S_Q22] + s[S_Q33])
        else:
            o[c + 4 : c + 12] = 0.0
        o[c + 12] = agl / top
        c += 13
        we, wn = s[S_WE], s[S_WN]
        o[c], o[c + 1], o[c + 2] = ahead(we, wn) / 8, right(we, wn) / 8, math.hypot(we, wn) / 8
        o[c + 3] = 1.0 / (1.0 + math.sqrt(s[S_P00] + s[S_P11]))
        o[c + 4] = f.reach(s, p, dx, dy, 0.0) * sink(a, b, vb) / vb - 1.0
        c += 5
        vm = (b / (3 * a)) ** 0.25
        o[c], o[c + 1], o[c + 2] = vb / sink(a, b, vb) / 40 - 1, vb / 28 - 1, sink(a, b, vm) - 0.6
        o[c + 3] = sink(a, b, 45.0) - 1.8
        o[c + 4] = p[P_D_MASS] / p[P_AREA] / 35.0 - 1
        o[c + 5] = p[P_V_TOP] / 50.0 - 1
        c += 6
        for q in range(f.CLIMBS):
            r = climbs[i, q]
            if r[3] > 0.0:
                u, v = r[0] - x, r[1] - y
                o[c] = math.tanh(ahead(u, v) / 8000.0)
                o[c + 1] = math.tanh(right(u, v) / 8000.0)
                o[c + 2], o[c + 3] = near(math.hypot(u, v)), r[2] / 3
                o[c + 4], o[c + 5], o[c + 6] = min(r[3] / 1800.0, 3.0), (r[4] - h) / 1000.0, 1.0
            else:
                o[c : c + 7] = 0.0
            c += 7
        o[c] = min(s[S_SINCE], 2400.0) / 1200.0
        o[c + 1] = max(climbs[i, 0, 2], climbs[i, 1, 2], climbs[i, 2, 2]) / 3
        o[c + 2] = min(s[S_N_CLIMB], 10.0) / 10.0
        c += 3
        o[c], o[c + 1], o[c + 2] = zi / 2000.0, wst / 3, math.tanh((zi - lcl) / 500.0)
        o[c + 3] = top / 2000.0
        o[c + 4] = weather(W, day, 0, f.CLOUD, x, y, t) / 100.0
        uu = weather(W, day, 0, f.U1, x, y, t)
        vv = weather(W, day, 0, f.V1, x, y, t)
        o[c + 5], o[c + 6] = ahead(uu, vv) / 8, right(uu, vv) / 8
        for q in range(3):
            tt = t + 3600.0 * (q + 1)
            ww = weather(W, day, 0, f.WST, x, y, tt)
            if q < 2:
                o[c + 7 + 2 * q] = ww / 3
                o[c + 8 + 2 * q] = (
                    f.ceiling(weather(W, day, 0, f.ZI, x, y, tt), weather(W, day, 0, f.LCL, x, y, tt)) / 2000.0
                )
            else:
                o[c + 11] = ww / 3
        tt = t + d / 22.0
        o[c + 12] = weather(W, day, 0, f.WST, wx[i, k], wy[i, k], tt) / 3
        o[c + 13] = (
            f.ceiling(
                weather(W, day, 0, f.ZI, wx[i, k], wy[i, k], tt),
                weather(W, day, 0, f.LCL, wx[i, k], wy[i, k], tt),
            )
            / 2000.0
        )
        # Hours until the forecast says thermals are nearly over.
        hours = 0.0
        while hours < 6.0 and weather(W, day, 0, f.WST, x, y, t + 3600.0 * hours) > 1.0:
            hours += 0.5
        o[c + 14] = hours / 3.0
        o[c + 15] = t / 18000.0 - 1.0
        o[c + 16] = season[day]
        c += 17
        best = np.zeros((3, 4))
        f.fields(s, p, best)
        for q in range(3):
            o[c] = math.tanh(ahead(best[q, 0], best[q, 1]) / 5000.0)
            o[c + 1] = math.tanh(right(best[q, 0], best[q, 1]) / 5000.0)
            o[c + 2], o[c + 3] = near(best[q, 2]), math.tanh((best[q, 3] - 250.0) / 400.0)
            c += 4
        # Lift map sampled on rays around the line to the next point. The map drifts with the wind.
        age = t - lift_at[i, 2]
        mx, my = x - lift_at[i, 0] - we * age, y - lift_at[i, 1] - wn * age
        for r in range(len(RANGES)):
            later = 1 if RANGES[r] > 4000.0 else 0
            for q in range(RAYS):
                g = 2 * math.pi * q / RAYS
                ca, sa = math.cos(g) * RANGES[r], math.sin(g) * RANGES[r]
                ex, ey = ca * ax + sa * ay, ca * ay - sa * ax
                o[c] = sample_map(lift[i, later], mx + ex, my + ey)
                c += 1
        o[c] = min(age, 1200.0) / 600.0
        o[c + 1] = sample_map(lift[i, 0], mx, my)
    return out
