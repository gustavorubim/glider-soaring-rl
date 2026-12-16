"""Fetch public NOAA HRRR grids around flat soaring sites.

Each region-day holds a 13 UTC forecast (what a pilot could have had before launch) and a
16 UTC run used as the simulated truth, so forecast error in training is real forecast error.
Source: the University of Utah Zarr copy of the NOAA archive on public S3, no key needed.
"""

import argparse
import datetime as dt
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments/results/world/hrrr"
OUT = ROOT / "data/world"
BASE = "https://hrrrzarr.s3.amazonaws.com/sfc"
# name: latitude, longitude, role
REGIONS = {
    "florida": (28.41, -81.84, "train"),
    "georgia": (31.99, -83.77, "train"),
    "texas": (31.49, -97.32, "train"),
    "illinois": (40.10, -88.60, "train"),
    "kansas": (38.07, -97.86, "unseen"),
}
HOURS = np.arange(16, 26)  # valid UTC hours, 25 is 01 UTC next day
N = 24  # cells per side
CELL = 6000.0  # metres
FIELDS = (
    ("surface", "HPBL"),
    ("surface", "SHTFL"),
    ("2m_above_ground", "TMP"),
    ("2m_above_ground", "DPT"),
    ("entire_atmosphere", "TCDC"),
    ("low_cloud_layer", "LCDC"),
    ("surface", "CAPE"),
    ("10m_above_ground", "UGRD"),
    ("10m_above_ground", "VGRD"),
    ("925mb", "UGRD"),
    ("925mb", "VGRD"),
    ("850mb", "UGRD"),
    ("850mb", "VGRD"),
    ("700mb", "UGRD"),
    ("700mb", "VGRD"),
    ("surface", "HGT"),
)
NAMES = tuple(f"{b}_{a}" for a, b in FIELDS)


def grid_index(lat, lon):
    """HRRR Lambert grid position (x, y) and the angle from grid north to true north."""
    r, p0, l0 = 6371229.0, math.radians(38.5), math.radians(-97.5)
    n = math.sin(p0)
    f = math.cos(p0) * math.tan(math.pi / 4 + p0 / 2) ** n / n
    rho0 = r * f / math.tan(math.pi / 4 + p0 / 2) ** n
    rho = r * f / math.tan(math.pi / 4 + math.radians(lat) / 2) ** n
    a = n * (math.radians(lon) - l0)
    return (
        (rho * math.sin(a) + 2697520.14) / 3000,
        (rho0 - rho * math.cos(a) + 1587306.15) / 3000,
        a,
    )


def calendar():
    """(region, day, split). March 2026 is left out because older studies used it for tuning."""
    out = []
    for k, (name, (_, _, role)) in enumerate(REGIONS.items()):
        for year, step, split in ((2023, 5, "train"), (2024, 5, "train"), (2025, 13, "val"), (2026, 5, "test")):
            if role == "unseen" and split != "test":
                continue
            if split == "test" and name not in ("florida", "kansas"):
                step = 15
            first = dt.date(year, 4, 2) if split == "test" else dt.date(year, 2, 10)
            day = first + dt.timedelta(days=k)
            while day <= dt.date(year, 10, 25):
                out.append((name, day.strftime("%Y%m%d"), split))
                day += dt.timedelta(days=step)
    return out


_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=64))


def get(url):
    path = CACHE / url[len(BASE) + 1 :].replace("/", "_")
    if path.exists():
        return path.read_bytes()
    for k in range(4):
        try:
            r = _session.get(url, timeout=60)
            if r.status_code in (403, 404):
                raise FileNotFoundError(url)
            r.raise_for_status()
            break
        except requests.RequestException:
            if k == 3:
                raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return r.content


def field(day, cycle, level, var, x0, y0):
    """(time, 24, 24) block means of one variable, time index 0 = one hour after the run."""
    import json

    from numcodecs import blosc

    root = f"{BASE}/{day}/{day}_{cycle:02d}z_fcst.zarr/{level}/{var}"
    spec = json.loads(get(f"{root}/{level}/{var}/.zarray"))
    nt, ny, nx = spec["chunks"]
    out = np.full((min(nt, spec["shape"][0]), 2 * N, 2 * N), np.nan)
    for cy in range(y0 // ny, (y0 + 2 * N - 1) // ny + 1):
        for cx in range(x0 // nx, (x0 + 2 * N - 1) // nx + 1):
            raw = get(f"{root}/{level}/{var}/0.{cy}.{cx}")
            a = np.frombuffer(blosc.decompress(raw), dtype=spec["dtype"]).reshape(nt, ny, nx)
            ys, xs = cy * ny, cx * nx
            j0, j1 = max(y0, ys), min(y0 + 2 * N, ys + ny)
            i0, i1 = max(x0, xs), min(x0 + 2 * N, xs + nx)
            out[:, j0 - y0 : j1 - y0, i0 - x0 : i1 - x0] = a[: len(out), j0 - ys : j1 - ys, i0 - xs : i1 - xs]
    return out.reshape(len(out), N, 2, N, 2).mean((2, 4))


def region_day(job):
    name, day, split = job
    lat, lon, _ = REGIONS[name]
    gx, gy, a = grid_index(lat, lon)
    x0, y0 = round(gx) - N, round(gy) - N
    runs = []
    try:
        for cycle in (13, 16):
            rows = []
            for level, var in FIELDS:
                f = field(day, cycle, level, var, x0, y0)
                want = HOURS - cycle - 1
                # The later run starts at 17 UTC. Hold its first hour back to 16 UTC.
                rows.append(f[np.clip(want, 0, len(f) - 1)])
            g = np.stack(rows, 1)
            for u in range(7, 15, 2):
                e, n = g[:, u].copy(), g[:, u + 1].copy()
                g[:, u], g[:, u + 1] = (
                    e * math.cos(a) + n * math.sin(a),
                    n * math.cos(a) - e * math.sin(a),
                )
            runs.append(g)
        g = np.stack(runs).astype(np.float32)
        if not np.isfinite(g).all() or np.abs(g).max() > 1e5:
            return job, None, "missing values"
        return job, g, "ok"
    except (FileNotFoundError, requests.RequestException, KeyError, ValueError) as e:
        return job, None, type(e).__name__


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--deps", default=str(ROOT / "experiments/results/flight-archive/deps"))
    a = p.parse_args()
    sys.path.insert(0, a.deps)
    from numcodecs import blosc

    blosc.set_nthreads(1)
    jobs = calendar()[: a.limit]
    good, grids, bad = [], [], {}
    with ThreadPoolExecutor(24) as pool:
        for k, (job, g, status) in enumerate(pool.map(region_day, jobs)):
            if g is None:
                bad[status] = bad.get(status, 0) + 1
            else:
                good.append(job)
                grids.append(g)
            if k % 50 == 49:
                print(k + 1, len(good), bad, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    region, day, split = map(np.array, zip(*good, strict=True))
    np.savez_compressed(
        OUT / "hrrr.npz", region=region, day=day, split=split, names=NAMES, hours=HOURS,
        grid=np.stack(grids).astype(np.float32),
    )
    print("saved", len(good), "of", len(jobs), bad)


if __name__ == "__main__":
    main()
