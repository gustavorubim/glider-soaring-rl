"""Batched glider flight: physics, instruments, a 1 Hz autopilot and what the pilot is shown.

Every array has one row per flight. `advance` flies all of them in parallel between decisions.
The pilot's inputs are written by `observe`, which reads only the INSTRUMENT columns of the state,
the forecast run and published maps. Columns before INSTRUMENT hold the hidden truth.
"""

import math

import numpy as np
from numba import njit, prange

from . import air
from .air import unit
from .gliders import G, best_glide, coefficients, density, sink, speed_to_fly, stall

J = dict(cache=True, fastmath=True, error_model="numpy")
P = dict(parallel=True, cache=True, fastmath=True, error_model="numpy")

# Up to 12 min delivery lag + 5 min scan interval + 10 min between images.
SCANS = 6
_TRUE = (
    "t x y h v psi phi dx dy wst top gnd cbase u0 v0 u1 v1 u2 v2 u3 v3 gw gu gv gu0 gv0 w_air "
    "te_lag netto_lag low floor circle_s cruise_s climb_gain circles done outcome phi_prev low_s "
    "dist0 height0 overrides score_idx "
    + " ".join(f"scan_{k}_{a}" for k in range(SCANS) for a in ("x", "y"))
)
_INSTR = (
    "gx gy gh ias tas gvx gvy hdg bank te netto we wn p00 p01 p11 net10 net30 te30 "
    "mode mode_t mode_h turn_avg ew er ex ey q00 q11 q22 q33 q02 q03 q23 since last_climb best_climb "
    "wp idx age_map n_climb agl_gnd mode_x mode_y drift_x drift_y mc_set spd_set hdg_set reach spare "
    "miss_var jump_var netto_old"
)
_STATE = (_TRUE + " " + _INSTR).split()
S = {k: i for i, k in enumerate(_STATE)}
INSTRUMENT = len(_TRUE.split())
NS = len(_STATE)
globals().update({"S_" + k.upper(): v for k, v in S.items()})

# Per-flight constants: hidden first, then what the pilot knows.
PARAMS = (
    "day row zmul wmul t_shift u_err v_err drag area mass cd0 k vne clmax lag te_noise ias_bias alt_bias "
    "field_seed field_prob rough limit t0 delay sat_drop alt_drift "
    "d_mass d_cd0 d_k n_wp goal km margin v_top roll cadence "
    "kf_noise kf_lag kf_miss kf_jump"
).split()
Q = {k: i for i, k in enumerate(PARAMS)}
NP = len(PARAMS)
globals().update({"P_" + k.upper(): v for k, v in Q.items()})

CRUISE, LEFT, RIGHT, LAND = 0, 1, 2, 3
FLYING, FINISHED, FIELD, CRASHED, TIMEOUT = 0, 1, 2, 3, 4
CLIMBS = 5  # remembered climbs: x, y, average, age, top, gain
NC = 6
FLOOR = 200.0  # metres above ground where the pilot must have committed to a field
RESERVE = 300.0
HALF = 72000.0  # half the region
LEVELS = np.array([10.0, 780.0, 1480.0, 3050.0])


@njit(inline="always", **J)
def rnd(r, i):
    """xorshift uniform."""
    a = r[i]
    a ^= a << np.uint64(13)
    a ^= a >> np.uint64(7)
    a ^= a << np.uint64(17)
    r[i] = a
    return float(a >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always", **J)
def gauss(r, i):
    return 1.7320508 * (rnd(r, i) + rnd(r, i) + rnd(r, i) + rnd(r, i) - 2.0)


@njit(inline="always", **J)
def angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(**J)
def weather(W, day, run, f, x, y, t):
    """Forecast grid value, linear in space and time. t is seconds after 16 UTC."""
    n = W.shape[-1]
    u = min(max((x + HALF) / 6000.0 - 0.5, 0.0), n - 1.001)
    v = min(max((y + HALF) / 6000.0 - 0.5, 0.0), n - 1.001)
    q = min(max(t / 3600.0, 0.0), W.shape[2] - 1.001)
    i, j, k = int(u), int(v), int(q)
    a, b, c = u - i, v - j, q - k
    o = 0.0
    for kk in range(2):
        g = W[day, run, k + kk, f]
        o += (c if kk else 1 - c) * (
            (1 - b) * ((1 - a) * g[j, i] + a * g[j, i + 1])
            + b * ((1 - a) * g[j + 1, i] + a * g[j + 1, i + 1])
        )
    return o


# Fields of the prepared weather table.
ZI, WST, LCL, CLOUD, U0, V0, U1, V1, U2, V2, U3, V3, ELEV = range(13)


@njit(inline="always", **J)
def ceiling(zi, lcl):
    """Usable top above ground: the mixed layer, or cloud base if cumulus form."""
    return max(min(zi, lcl), 150.0)


@njit(inline="always", **J)
def profile(z, a, b, c, d):
    if z <= LEVELS[1]:
        # Well mixed above a shallow surface layer.
        q = max(z, 10.0)
        f = min(1.0, math.log(q / 2.0) / math.log(200.0 / 2.0))
        lo = math.log(5.0) / math.log(100.0)
        f = (f - lo) / (1 - lo)
        return a + (b - a) * f
    if z <= LEVELS[2]:
        f = (z - LEVELS[1]) / (LEVELS[2] - LEVELS[1])
        return b + (c - b) * f
    f = min(1.0, (z - LEVELS[2]) / (LEVELS[3] - LEVELS[2]))
    return c + (d - c) * f


@njit(**J)
def refresh(s, p, sky, W):
    """Local truth at the glider, updated once per decision."""
    d, x, y, t = int(p[P_DAY]), s[S_X], s[S_Y], s[S_T] + p[P_T_SHIFT]
    zi = weather(W, d, 1, ZI, x, y, t) * p[P_ZMUL]
    lcl = weather(W, d, 1, LCL, x, y, t)
    s[S_TOP] = ceiling(zi, lcl)
    s[S_CBASE] = lcl if zi > lcl else 0.0
    s[S_WST] = weather(W, d, 1, WST, x, y, t) * p[P_WMUL]
    s[S_GND] = weather(W, d, 1, ELEV, x, y, 0.0)
    for k in range(4):
        s[S_U0 + 2 * k] = weather(W, d, 1, U0 + 2 * k, x, y, t) + p[P_U_ERR]
        s[S_V0 + 2 * k] = weather(W, d, 1, V0 + 2 * k, x, y, t) + p[P_V_ERR]


@njit(inline="always", **J)
def drift(s):
    """Thermals move with the mean wind of the layer they fill (m/s east, north)."""
    if s[S_TOP] > 1200.0:
        return 0.5 * (s[S_U1] + s[S_U2]), 0.5 * (s[S_V1] + s[S_V2])
    return s[S_U1], s[S_V1]


@njit(**J)
def init_scans(s, sky):
    """Backfill the prelaunch scans with constant initial advection."""
    for k in range(SCANS):
        n = math.floor(s[S_T] / 300.0) - k
        i = S_SCAN_0_X + 2 * (n % SCANS)
        age = s[S_T] - 300.0 * n
        s[i] = s[S_DX] - age * sky[air.DU]
        s[i + 1] = s[S_DY] - age * sky[air.DV]


@njit(**J)
def wind_kf(s, r, i):
    """Horizontal wind from GPS velocity and true airspeed alone, without a compass."""
    s[S_P00] += 0.004
    s[S_P11] += 0.004
    ax, ay = s[S_GVX] - s[S_WE], s[S_GVY] - s[S_WN]
    v = math.hypot(ax, ay) + 1e-6
    hx, hy = -ax / v, -ay / v
    p00, p01, p11 = s[S_P00], s[S_P01], s[S_P11]
    a, b = p00 * hx + p01 * hy, p01 * hx + p11 * hy
    q = hx * a + hy * b + 1.5
    e = s[S_TAS] - v
    if e * e < 25.0 * q:
        ka, kb = a / q, b / q
        s[S_WE] += ka * e
        s[S_WN] += kb * e
        s[S_P00], s[S_P01], s[S_P11] = p00 - ka * a, p01 - ka * b, p11 - kb * b


@njit(**J)
def core_kf(s, p):
    """Thermal strength, radius and centre from recent netto readings (an ArduSoar-style filter).

    Options, all off at zero: kf_noise replaces the fixed noise variance of 0.2, kf_lag (s) pairs a reading with where
    the glider was when it met that air, and kf_miss and kf_jump raise the noise with the filter's own recent
    errors and with second-to-second changes of the reading.
    """
    w, rad, cx, cy = s[S_EW], s[S_ER], s[S_EX], s[S_EY]
    dx, dy = s[S_GX] - cx, s[S_GY] - cy
    lag = p[P_KF_LAG]
    if lag > 0.0:
        v = max(s[S_TAS], 12.0)
        half = 0.5 * lag * G * math.tan(min(max(s[S_BANK], -1.2), 1.2)) / v
        back = v * lag * (math.sin(half) / half if abs(half) > 1e-3 else 1.0)
        dx -= back * math.sin(s[S_HDG] - half)
        dy -= back * math.cos(s[S_HDG] - half)
    noise = p[P_KF_NOISE] if p[P_KF_NOISE] > 0.0 else 0.2
    noise = max(noise, p[P_KF_MISS] * s[S_MISS_VAR] + p[P_KF_JUMP] * s[S_JUMP_VAR])
    r2 = rad * rad
    e = math.exp(-(dx * dx + dy * dy) / r2)
    h0, h1 = e, w * e * 2 * (dx * dx + dy * dy) / (r2 * rad)
    h2, h3 = w * e * 2 * dx / r2, w * e * 2 * dy / r2
    q0, q1 = s[S_Q00] + 0.0005, s[S_Q11] + 0.6
    a, b, c = s[S_Q22] + 40.0, s[S_Q33] + 40.0, s[S_Q23]
    s0, s1, s2, s3 = q0 * h0, q1 * h1, a * h2 + c * h3, c * h2 + b * h3
    v = h0 * s0 + h1 * s1 + h2 * s2 + h3 * s3 + noise
    miss = s[S_NETTO] - w * e
    s[S_MISS_VAR] += (min(max(miss * miss - (v - noise), 0.0), 25.0) - s[S_MISS_VAR]) / 20.0
    y = min(max(s[S_NETTO] - w * e, -3.0), 3.0)
    k0, k1, k2, k3 = s0 / v, s1 / v, s2 / v, s3 / v
    s[S_EW] = min(max(w + k0 * y, 0.2), 9.0)
    s[S_ER] = min(max(rad + k1 * y, 60.0), 450.0)
    s[S_EX] = cx + min(max(k2 * y, -80.0), 80.0)
    s[S_EY] = cy + min(max(k3 * y, -80.0), 80.0)
    s[S_Q00] = max(q0 - k0 * s0, 0.01)
    s[S_Q11] = max(q1 - k1 * s1, 20.0)
    s[S_Q22] = max(a - k2 * s2, 60.0)
    s[S_Q33] = max(b - k3 * s3, 60.0)
    s[S_Q23] = c - k2 * s3


@njit(**J)
def begin_circle(s, side):
    s[S_MODE] = side
    s[S_MODE_T] = 0.0
    s[S_MODE_H] = s[S_GH]
    s[S_MODE_X], s[S_MODE_Y] = s[S_GX], s[S_GY]
    s[S_TURN_AVG] = s[S_TE30]
    # First guess: the core is abeam on the side chosen, about one turn radius out.
    a = s[S_HDG] + (math.pi / 2 if side == RIGHT else -math.pi / 2)
    s[S_EX] = s[S_GX] + 90.0 * math.sin(a)
    s[S_EY] = s[S_GY] + 90.0 * math.cos(a)
    s[S_EW] = max(1.0, s[S_NET10])
    s[S_ER] = 180.0
    s[S_Q00], s[S_Q11], s[S_Q22], s[S_Q33], s[S_Q23] = 1.5, 1500.0, 8000.0, 8000.0, 0.0


@njit(**J)
def end_circle(s, climbs):
    """Store a finished climb in the pilot's notebook."""
    if s[S_MODE_T] >= 40.0:
        for k in range(CLIMBS - 1, 0, -1):
            climbs[k] = climbs[k - 1]
        gain = s[S_GH] - s[S_MODE_H]
        climbs[0, 0], climbs[0, 1] = s[S_EX], s[S_EY]
        climbs[0, 2] = gain / s[S_MODE_T]
        climbs[0, 3] = 0.0
        climbs[0, 4] = s[S_GH]
        climbs[0, 5] = gain
        s[S_LAST_CLIMB] = climbs[0, 2]
        s[S_N_CLIMB] += 1
        s[S_CIRCLES] += 1
    s[S_SINCE] = 0.0


@njit(**J)
def second(s, p, sky, vol, meta, climbs, r, i, cmd):
    """One second of flight. cmd: bank target (rad), indicated airspeed target (m/s)."""
    z = s[S_H] - s[S_GND]
    rho = density(s[S_H])
    a, b = coefficients(p[P_AREA], p[P_MASS], p[P_CD0] * p[P_DRAG], p[P_K], rho)
    sigma = math.sqrt(rho / 1.225)
    # Roll, then speed. Speed changes trade against height.
    limit = p[P_ROLL]
    phi = s[S_PHI] + min(max(cmd[0] - s[S_PHI], -limit), limit)
    v = s[S_V]
    vs = stall(p[P_AREA], p[P_MASS], p[P_CLMAX], rho)
    load = min(1.0 / math.cos(phi), (v / (1.02 * vs)) ** 2)
    load = max(load, 1.0)
    phi = math.copysign(min(abs(phi), math.acos(1.0 / load)), phi)
    low = 1.08 * vs * math.sqrt(1.0 / math.cos(phi))
    goal = min(max(cmd[1] / sigma, low), 0.92 * p[P_VNE] / max(sigma, 0.8))
    v2 = v + min(max(goal - v, -1.2), 1.2)
    vm = 0.5 * (v + v2)
    sk = sink(a, b, vm, 1.0 / math.cos(phi))
    # Air: thermals, gusts and wind.
    lift = air.vertical(sky, vol, meta, s[S_X], s[S_Y], z, s[S_T], s[S_DX], s[S_DY], s[S_WST], s[S_TOP])
    rough = p[P_ROUGH] * (0.12 * s[S_WST] + 0.16 * abs(lift)) * min(1.0, z / 150.0)
    s[S_GW] = 0.75 * s[S_GW] + 0.66 * rough * gauss(r, i)
    s[S_GU] = 0.85 * s[S_GU] + 0.53 * rough * 1.3 * gauss(r, i)
    s[S_GV] = 0.85 * s[S_GV] + 0.53 * rough * 1.3 * gauss(r, i)
    w = lift + s[S_GW]
    u = profile(z, s[S_U0], s[S_U1], s[S_U2], s[S_U3]) + s[S_GU]
    vv = profile(z, s[S_V0], s[S_V1], s[S_V2], s[S_V3]) + s[S_GV]
    s[S_W_AIR] = lift
    # Coordinated turn, flown along the arc.
    turn = G * math.tan(0.5 * (phi + s[S_PHI])) / vm
    mid = s[S_PSI] + 0.5 * turn
    s[S_PSI] = angle(s[S_PSI] + turn)
    s[S_X] += vm * math.sin(mid) + u
    s[S_Y] += vm * math.cos(mid) + vv
    s[S_H] += w - sk - (v2 * v2 - v * v) / (2 * G)
    s[S_V] = v2
    s[S_PHI_PREV], s[S_PHI] = s[S_PHI], phi
    s[S_T] += 1.0
    du, dv = drift(s)
    s[S_DX] += du
    s[S_DY] += dv
    # Retain the actual displacement at each scan, even when wind later changes.
    scan = math.floor(s[S_T] / 300.0)
    elapsed = s[S_T] - 300.0 * scan
    if elapsed < 1.0:
        slot = S_SCAN_0_X + 2 * (scan % SCANS)
        s[slot], s[slot + 1] = s[S_DX] - du * elapsed, s[S_DY] - dv * elapsed
    # Instruments.
    s[S_GX] = s[S_X] + 2.0 * gauss(r, i)
    s[S_GY] = s[S_Y] + 2.0 * gauss(r, i)
    bias = p[P_ALT_BIAS] + p[P_ALT_DRIFT] * ((s[S_T] - p[P_T0]) / 3600.0)
    s[S_GH] = s[S_H] + bias + gauss(r, i)
    s[S_IAS] = v2 * sigma * p[P_IAS_BIAS] + 0.3 * gauss(r, i)
    s[S_TAS] = s[S_IAS] / math.sqrt(density(s[S_GH]) / 1.225)
    s[S_GVX] = vm * math.sin(mid) + u + 0.12 * gauss(r, i)
    s[S_GVY] = vm * math.cos(mid) + vv + 0.12 * gauss(r, i)
    s[S_HDG] = angle(math.atan2(s[S_GVX] - s[S_WE], s[S_GVY] - s[S_WN]))
    s[S_BANK] = phi + 0.03 * gauss(r, i)
    # Project the gust *change* onto the mid-step air track. A headwind step
    # gives a positive transient. Keep the existing half-response and lag.
    along = (s[S_GU] - s[S_GU0]) * math.sin(mid) + (s[S_GV] - s[S_GV0]) * math.cos(mid)
    surge = -along * vm / G * 0.5
    s[S_GU0], s[S_GV0] = s[S_GU], s[S_GV]
    te = w - sk + surge
    s[S_TE_LAG] += (te - s[S_TE_LAG]) / (1.0 + p[P_LAG])
    s[S_TE] = s[S_TE_LAG] + p[P_TE_NOISE] * gauss(r, i)
    da, db = coefficients(p[P_AREA], p[P_D_MASS], p[P_D_CD0], p[P_D_K], density(s[S_GH]))
    # Netto adds back the sink the declared polar expects, so polar errors leak into it.
    s[S_NETTO] = s[S_TE] + sink(da, db, max(s[S_TAS], 12.0), 1.0 / math.cos(min(abs(s[S_BANK]), 1.2)))
    jump = s[S_NETTO] - s[S_NETTO_OLD]
    s[S_JUMP_VAR] += (0.5 * min(jump * jump, 25.0) - s[S_JUMP_VAR]) / 30.0
    s[S_NETTO_OLD] = s[S_NETTO]
    wind_kf(s, r, i)
    s[S_NET10] += (s[S_NETTO] - s[S_NET10]) / 8.0
    s[S_NET30] += (s[S_NETTO] - s[S_NET30]) / 30.0
    s[S_TE30] += (s[S_TE] - s[S_TE30]) / 25.0
    s[S_MODE_T] += 1.0
    s[S_SINCE] += 1.0
    for k in range(CLIMBS):
        climbs[k, 0] += s[S_WE]
        climbs[k, 1] += s[S_WN]
        climbs[k, 3] += 1.0
    s[S_DRIFT_X] += s[S_WE]
    s[S_DRIFT_Y] += s[S_WN]
    s[S_EX] += s[S_WE]
    s[S_EY] += s[S_WN]
    if s[S_MODE] == LEFT or s[S_MODE] == RIGHT:
        core_kf(s, p)
        s[S_CIRCLE_S] += 1.0
        s[S_TURN_AVG] += (s[S_TE] - s[S_TURN_AVG]) / 22.0
    else:
        s[S_CRUISE_S] += 1.0


@njit(**J)
def autopilot(s, p, act, target, cmd):
    """Turn a plan into bank and airspeed, once a second, from instruments only.

    act: heading offset (rad), MacCready value (m/s), bank (rad), core shift ahead, core shift right.
    """
    rho = density(s[S_GH])
    a, b = coefficients(p[P_AREA], p[P_D_MASS], p[P_D_CD0], p[P_D_K], rho)
    vs = stall(p[P_AREA], p[P_D_MASS], p[P_CLMAX], rho)
    sigma = math.sqrt(rho / 1.225)
    if s[S_MODE] == LEFT or s[S_MODE] == RIGHT:
        side = 1.0 if s[S_MODE] == RIGHT else -1.0
        bank = act[2]
        v = max(1.22 * vs * math.sqrt(1 / math.cos(bank)), 0.80 * best_glide(a, b) * math.sqrt(1 / math.cos(bank)))
        rad = v * v / (G * math.tan(bank))
        ox, oy = s[S_GX] - s[S_EX] - act[3], s[S_GY] - s[S_EY] - act[4]
        d = math.hypot(ox, oy) + 1e-6
        # Desired course: tangent to the circle, bent in or out by the radial error.
        bearing = math.atan2(ox, oy)
        err = min(max((d - rad) / rad, -1.0), 1.6)
        want = bearing + side * (math.pi / 2 + 0.9 * err)
        dpsi = angle(want - s[S_HDG])
        cmd[0] = side * min(max(bank + 0.9 * side * dpsi, 0.12), min(bank + 0.35, 1.0))
        cmd[1] = v * sigma
    else:
        # Hold a ground track: crab into the estimated wind.
        track = target + act[0]
        v = max(s[S_TAS], 15.0)
        cross = s[S_WE] * math.cos(track) - s[S_WN] * math.sin(track)
        hdg = track - math.asin(min(max(cross / v, -0.8), 0.8))
        e = angle(hdg - s[S_HDG])
        cmd[0] = min(max(1.6 * e, -0.75), 0.75)
        air_now = min(max(0.6 * s[S_NET10], -2.5), 2.5)
        v = speed_to_fly(a, b, act[1] - air_now, 1.15 * vs, p[P_V_TOP] / sigma)
        cmd[1] = v * sigma


@njit(**J)
def reach(s, p, tx, ty, mc=0.0):
    """Glide ratio over the ground towards a point at a MacCready setting, with estimated wind."""
    a, b = coefficients(p[P_AREA], p[P_D_MASS], p[P_D_CD0], p[P_D_K], density(s[S_GH]))
    v = speed_to_fly(a, b, mc, 14.0, p[P_V_TOP])
    d = math.hypot(tx, ty) + 1e-6
    along = (s[S_WE] * tx + s[S_WN] * ty) / d
    cross = (s[S_WE] * ty - s[S_WN] * tx) / d
    gs = math.sqrt(max(v * v - cross * cross, 9.0)) + along
    return max(gs, 3.0) / sink(a, b, v)


@njit(**J)
def fields(s, p, best):
    """The three landing fields with the most arrival height. Rows: east, north, distance, arrival height."""
    best[:, 3] = -9999.0
    best[:, 0], best[:, 1], best[:, 2] = 0.0, 0.0, 30000.0
    size = 2500.0
    ci, cj = math.floor(s[S_GX] / size), math.floor(s[S_GY] / size)
    agl = s[S_GH] - s[S_AGL_GND]
    for i in range(ci - 3, ci + 4):
        for j in range(cj - 3, cj + 4):
            h = air.key(p[P_FIELD_SEED], i, j, 5)
            if unit(h, 0) > p[P_FIELD_PROB]:
                continue
            x = (i + unit(h, 1)) * size - s[S_GX]
            y = (j + unit(h, 2)) * size - s[S_GY]
            d = math.hypot(x, y)
            up = agl - d / (0.7 * reach(s, p, x, y))
            if up > best[2, 3]:
                k = 2
                while k > 0 and up > best[k - 1, 3]:
                    best[k] = best[k - 1]
                    k -= 1
                best[k, 0], best[k, 1], best[k, 2], best[k, 3] = x, y, d, up


@njit(**J)
def to_go(s, p, wx, wy, k, mc):
    """Distance left and the height a MacCready glide home would need, from estimates only."""
    n = int(p[P_N_WP])
    x, y = s[S_GX], s[S_GY]
    d, need = 0.0, 0.0
    for q in range(k, n):
        tx, ty = wx[q] - x, wy[q] - y
        leg = math.hypot(tx, ty)
        if q == n - 1:
            leg = max(leg - 2500.0, 0.0)
        d += leg
        need += leg / reach(s, p, tx, ty, mc)
        x, y = wx[q], wy[q]
    return d, need


@njit(**J)
def potential(s, p, wx, wy, reward):
    """Shaping potential, scaled by the task: route covered plus usable height."""
    d, need = to_go(s, p, wx, wy, int(s[S_SCORE_IDX]), 1.0)
    h = s[S_GH] - p[P_GOAL] - 300.0
    # Height counts as the distance it can glide, up to what is needed to get home.
    surplus = min(h - need, 0.0)
    return reward[0] * (surplus / 1000.0) - reward[1] * d / 1000.0 / p[P_KM] * 10.0


@njit(**P)
def advance(st, pr, sky, W, vol, meta, climbs, wx, wy, act, kind, reward, rew, rng, seconds, log):
    """Fly every live glider for `seconds` with its current plan. Adds to `rew` and sets outcomes.

    log: (n, seconds, 4) record of air-frame position east and north, netto and bank, or (n, 0, 4) to skip it.
    """
    for i in prange(len(st)):
        s, p = st[i], pr[i]
        if s[S_DONE] > 0.5:
            continue
        refresh(s, p, sky[i], W)
        # Look up the public, static elevation grid at the instrument fix.
        s[S_AGL_GND] = weather(W, int(p[P_DAY]), 0, ELEV, s[S_GX], s[S_GY], 0.0)
        cmd = np.zeros(2)
        best = np.zeros((3, 4))
        a = act[i]
        before = potential(s, p, wx[i], wy[i], reward)
        mode = int(s[S_MODE])
        want = int(kind[i])
        if want != mode:
            if mode in (LEFT, RIGHT):
                end_circle(s, climbs[i])
            if want in (LEFT, RIGHT):
                begin_circle(s, want)
            else:
                s[S_MODE], s[S_MODE_T], s[S_MODE_H] = want, 0.0, s[S_GH]
        s[S_MC_SET], s[S_HDG_SET], s[S_SPD_SET] = a[1], a[0], a[2]
        gain = 0.0
        plan = a.copy()
        for q in range(seconds):
            k = int(s[S_IDX])
            if q % 5 == 0 and want != LAND and p[P_MARGIN] > 0.0:
                # Field guard, the same for every pilot: go before the last field slips out of reach.
                up = s[S_GH] - s[S_AGL_GND]
                if up < 600.0 and (want == CRUISE or s[S_TE30] < 0.3):
                    fields(s, p, best)
                    if best[0, 2] > 1400.0 + 18.0 * (up - FLOOR) - p[P_MARGIN]:
                        if want in (LEFT, RIGHT):
                            end_circle(s, climbs[i])
                        s[S_OVERRIDES] += 1.0
                        want = LAND
                        s[S_MODE], s[S_MODE_T], s[S_MODE_H] = LAND, 0.0, s[S_GH]
            if want == LAND:
                fields(s, p, best)
                target = math.atan2(best[0, 0], best[0, 1])
                plan[0], plan[1] = 0.0, 0.0
            else:
                target = math.atan2(wx[i, k] - s[S_GX], wy[i, k] - s[S_GY])
            autopilot(s, p, plan, target, cmd)
            second(s, p, sky[i], vol, meta, climbs[i], rng, i, cmd)
            if q < log.shape[1]:
                log[i, q, 0], log[i, q, 1] = s[S_GX] - s[S_DRIFT_X], s[S_GY] - s[S_DRIFT_Y]
                log[i, q, 2], log[i, q, 3] = s[S_NETTO], s[S_BANK]
            agl = s[S_H] - s[S_GND]
            s[S_LOW] = min(s[S_LOW], agl)
            if agl < RESERVE:
                s[S_LOW_S] += 1.0
                gain -= reward[6] * (RESERVE - agl) / 100.0
            gain -= reward[5] / p[P_LIMIT]
            # The flight computer sees GPS, while task scoring uses physical position.
            # A grazing fix need not agree with the scorer. Never feed that back.
            n = int(p[P_N_WP])
            if k < n - 1 and math.hypot(wx[i, k] - s[S_GX], wy[i, k] - s[S_GY]) < 500.0:
                s[S_IDX] += 1
            score = int(s[S_SCORE_IDX])
            near = math.hypot(wx[i, score] - s[S_X], wy[i, score] - s[S_Y])
            if score < n - 1 and near < 500.0:
                s[S_SCORE_IDX] += 1
            elif score == n - 1 and near < 3000.0:
                s[S_DONE], s[S_OUTCOME] = 1.0, FINISHED
                left = 1.0 - (s[S_T] - p[P_T0]) / p[P_LIMIT]
                gain += reward[2] + reward[3] * left
                if s[S_LOW] >= RESERVE:
                    gain += reward[7]
                break
            if agl < FLOOR:
                fields(s, p, best)
                safe = best[0, 2] < 10.0 * (agl - 50.0)
                s[S_DONE], s[S_OUTCOME] = 1.0, (FIELD if safe else CRASHED)
                gain -= reward[4] if safe else reward[8]
                break
            if s[S_T] - p[P_T0] >= p[P_LIMIT] or abs(s[S_X]) > HALF or abs(s[S_Y]) > HALF:
                s[S_DONE], s[S_OUTCOME] = 1.0, TIMEOUT
                gain -= reward[4]
                break
        if s[S_DONE] > 0.5 and s[S_OUTCOME] != FINISHED:
            d, _ = to_go(s, p, wx[i], wy[i], int(s[S_SCORE_IDX]), 1.0)
            # A failed task may not bank time it did not use.
            gain -= reward[5] * (1.0 - (s[S_T] - p[P_T0]) / p[P_LIMIT])
            gain += reward[9] * max(0.0, 1.0 - d / 1000.0 / p[P_KM])
        after = 0.0 if s[S_DONE] > 0.5 else potential(s, p, wx[i], wy[i], reward)
        rew[i] = gain + reward[10] * after - before
