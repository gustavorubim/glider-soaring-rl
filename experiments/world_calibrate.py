"""Compare how the batched world flies with real contest logs, using aggregates only.

Usage: world_calibrate.py [flights]. Needs the local log table, which is never committed.
Writes docs/world/calibration.json. Set NUMBA_NUM_THREADS to leave room for other jobs.
Tuning uses the 2024 dates. The 2026 dates are a held-out check.
"""

import json
import sys

import numpy as np
import pandas as pd

from soaring_rl.world import fleet
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic

LOGS = fleet.ROOT / "experiments/results/flight-archive/fixes.csv"
DT = 5.0
# The conventional pilot adapts to each sky: the preset that finishes most often is the one measured.
BASE = dict(mc_scale=0.559, mc_min=0.385, enter=0.9, leave=0.85, low=0.471, top=0.957, detour=0.0, spread=0.733, margin=0.17, bank=0.62, search=0.69)
PILOTS = [BASE | c for c in (
    {}, dict(enter=1.29, leave=1.01), dict(bank=0.52), dict(mc_scale=0.4),
)]  # fmt: skip


def wstar(heat, zi, temp):
    return (9.81 / temp * np.clip(heat, 0, None) / (1.15 * 1005) * zi) ** (1 / 3)


def runs(mask):
    """(start, stop) index pairs of the true stretches."""
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2], strict=True))


def segment(t, x, y, h, we, wn, zi, wst, elev=0.0):
    """Climbs and glides from 5 s positions, using nothing but the track and the forecast."""
    n = len(t)
    if n < 120:
        return [], [], None
    vx, vy = np.diff(x) / DT, np.diff(y) / DT
    ax, ay = vx - we[:-1], vy - wn[:-1]
    psi = np.arctan2(ax, ay)
    turn = np.r_[0, (np.diff(psi) + np.pi) % (2 * np.pi) - np.pi]
    # Circling: at least 160 degrees one way over 40 s.
    sweep = np.convolve(turn, np.ones(8), "same")
    c = np.abs(sweep) > np.radians(160)
    for a, b in runs(~c):
        if b - a <= 5 and a > 0 and b < len(c):
            c[a:b] = True
    found = [(a, b) for a, b in runs(c) if (b - a) * DT >= 45 and h[a:b].min() - elev > 150]
    climbs, glides = [], []
    for a, b in found:
        th = np.abs(np.median(turn[a:b]))
        v = np.median(np.hypot(ax[a:b], ay[a:b])) * (th / 2) / np.sin(th / 2)
        climbs.append(dict(
            rate=(h[b] - h[a]) / (t[b] - t[a]), seconds=t[b] - t[a], gain=h[b] - h[a], radius=v * DT / max(th, 0.05),
            circle_speed=v, ws=wst[a], zi=zi[a], ratio=(h[b] - h[a]) / (t[b] - t[a]) / max(wst[a], 0.3),
            base=(h[a] - elev) / zi[a], top=(h[b] - elev) / zi[a],
        ))  # fmt: skip
    for (_, a), (b, _) in zip(found[:-1], found[1:], strict=True):
        if (b - a) * DT < 60:
            continue
        s = np.hypot(vx[a:b], vy[a:b])
        glides.append(dict(
            distance=np.hypot(x[b] - x[a], y[b] - y[a]) / 1000, ground_speed=s.mean(), airspeed=np.hypot(ax[a:b], ay[a:b]).mean(),
            sink=(h[a] - h[b]) / (t[b] - t[a]), ld=min(120.0, s.sum() * DT / max(h[a] - h[b], 1.0)),
        ))  # fmt: skip
    if len(found) < 3:
        return climbs, glides, None
    a, b = found[0][0], found[-1][1]
    z = (h[a:b] - elev) / zi[a:b]
    share = sum(q - p for p, q in found) / (b - a)
    kmh = 3.6 * sum(np.hypot(x[q] - x[p], y[q] - y[p]) for (_, p), (q, _) in zip(found[:-1], found[1:], strict=True)) / (t[b - 1] - t[a])
    return climbs, glides, dict(circling=share, z10=np.quantile(z, 0.1), z50=np.median(z), z90=np.quantile(z, 0.9), kmh=kmh)


def collect(tracks):
    """Tables over all flights: climbs, glides, flights."""
    c, g, w = [], [], []
    for k, tr in enumerate(tracks):
        a, b, r = segment(*tr)
        c += [dict(q, flight=k) for q in a]
        g += [dict(q, flight=k) for q in b]
        w += [r] if r else []
    return pd.DataFrame(c), pd.DataFrame(g), pd.DataFrame(w)


def real(first, last):
    d = pd.read_csv(LOGS, usecols="flight_id utc lat lon alt_m wind_e wind_n pbl_m temp_k heat_w_m2".split())
    d["t"] = pd.to_datetime(d.utc).astype("int64") / (1e9 if "ns" in str(pd.to_datetime(d.utc).dtype) else 1e6 if "us" in str(pd.to_datetime(d.utc).dtype) else 1)
    d = d[(d.utc >= first) & (d.utc < last)]
    for _, q in d.groupby("flight_id", sort=False):
        q = q.drop_duplicates("t")
        t = q.t.to_numpy(float)
        # Long gaps split a flight.
        for part in np.split(np.arange(len(q)), np.flatnonzero(np.diff(t) > 20) + 1):
            if len(part) < 120:
                continue
            p = q.iloc[part]
            s = np.arange(t[part[0]], t[part[-1]], DT)

            def at(name, p=p, s=s, part=part):
                return np.interp(s, t[part], p[name].to_numpy(float))

            lat = at("lat")
            zi, heat = at("pbl_m"), at("heat_w_m2")
            yield (
                s, (at("lon") + 81.8) * 111320 * np.cos(np.radians(lat.mean())), (lat - 28.4) * 111132, at("alt_m"),
                at("wind_e"), at("wind_n"), np.clip(zi, 200, None), wstar(heat, zi, at("temp_k")), 25.0,
            )  # fmt: skip


def seeds(n, ws, zi, first=930_000_000):
    """Florida spring flights whose forecast resembles the logged days."""
    b, out, k = fleet.Book.load(), [], first
    pool = fleet.starts("train", ("florida",))
    ok = {
        (b.day[i], h) for i, h in pool
        if 1 <= h <= 4 and "0215" <= str(b.day[i])[4:] <= "0430" and ws[0] < b.wst[i, h] < ws[1] and zi[0] < b.zi[i, h] < zi[1]
    }  # fmt: skip
    while len(out) < n:
        r = fleet.scenario(k, regions=("florida",))[4]
        if any(str(d) == r["day"] and h == r["hour"] for d, h in ok):
            out.append(k)
        k += 1
    return out


def world(queue, tune, pilot):
    """Fly the conventional pilot and return its tracks sampled every 5 s."""
    flt = fleet.Fleet(len(queue), queue=list(queue), reward=dict(fleet.REWARD), regions=("florida",), tune=tune, seconds=int(DT))
    cols = [f.S[k] for k in ("t", "gx", "gy", "gh", "u1", "v1", "done")]
    err = flt.pr[:, [f.Q["u_err"], f.Q["v_err"]]].copy()
    day = flt.pr[:, f.Q["day"]].astype(int)
    rows = []
    while (flt.st[:, f.S["done"]] < 0.5).any() and len(rows) < 4000:
        flt.step(*classic(flt.observe(), pilot, use_map=False))
        rows.append(flt.st[:, cols].copy())
    a = np.stack(rows)
    W = flt.book.W
    elev = flt.pr[:, f.Q["goal"]]
    out = []
    for i in range(flt.n):
        live = a[:, i, 6] < 0.5
        q = a[live, i]
        if len(q) < 120:
            continue
        # The same forecast values the logs carry: grid mean over the middle of the region.
        g = W[day[i], 0, :, :, 8:16, 8:16].mean((2, 3))
        hour = q[:, 0] / 3600
        zi, ws = (np.interp(hour, np.arange(len(g)), g[:, k]) for k in (f.ZI, f.WST))
        out.append((q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4] - err[i, 0], q[:, 5] - err[i, 1], zi, ws, elev[i]))
    return out, dict(finished=float((flt.st[:, f.S["outcome"]] == 1).mean()))


def table(c, g, w):
    """Quartiles of every measure. Nothing here identifies a flight."""
    out = dict(climbs=len(c), glides=len(g), flights=len(w))
    good = c[c.gain > 50]
    out["failed_climbs"] = float((c.gain <= 50).mean())
    for name, d, keys in (
        ("climb", good, "rate ratio seconds gain radius circle_speed base top ws zi".split()),
        ("glide", g, "distance ground_speed airspeed sink ld".split()),
        ("flight", w, "circling z10 z50 z90 kmh".split()),
    ):
        for k in keys:
            out[f"{name}_{k}"] = [round(float(v), 3) for v in d[k].quantile([0.25, 0.5, 0.75])]
    for lo, hi in ((1.2, 1.8), (1.8, 2.2), (2.2, 3.2)):
        q = good[good.ws.between(lo, hi)]
        if len(q) > 40:
            out[f"rate_wstar_{lo}_{hi}"] = round(float(q.rate.median()), 3)
    for lo, hi in ((600, 1200), (1200, 1600), (1600, 2400)):
        q = good[good.zi.between(lo, hi)]
        if len(q) > 40:
            out[f"rate_depth_{lo}_{hi}"] = round(float(q.rate.median()), 3)
    return out


KEYS = "climb_rate climb_ratio climb_seconds climb_gain climb_radius climb_circle_speed climb_base climb_top glide_distance glide_ground_speed glide_airspeed glide_sink glide_ld flight_circling flight_z50 flight_kmh climb_ws climb_zi".split()


def show(arms):
    print(pd.DataFrame({a: {k: t[k][1] if isinstance(t[k], list) else t[k] for k in [*KEYS, "failed_climbs", "climbs", "flights", "finished"] if k in t} for a, t in arms.items()}).round(2).to_string(), flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 384
    logs = {"logs 2024": table(*collect(real("2024", "2025"))), "logs 2026": table(*collect(real("2026", "2027")))}
    show(logs)
    cands = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"large-eddy fit": {}}
    r = logs["logs 2024"]
    q = seeds(n, (r["climb_ws"][0] - 0.15, r["climb_ws"][2] + 0.15), (r["climb_zi"][0] - 100, r["climb_zi"][2] + 100))
    for name, change in cands.items():
        tune = {**fleet.TUNE, **change}
        tries = [world(q, tune, p) for p in PILOTS]
        k = int(np.argmax([t[1]["finished"] for t in tries]))
        tr, info = tries[k]
        logs["world: " + name] = table(*collect(tr)) | info | dict(pilot=PILOTS[k], tune=tune)
        show({name: logs["world: " + name]})
    show(logs)
    path = fleet.ROOT / "docs/world/calibration.json"
    path.write_text(json.dumps(logs, indent=1))
