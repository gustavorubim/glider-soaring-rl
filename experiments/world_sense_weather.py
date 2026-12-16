"""Fetch forecast days for the final test of the sensing study. Nothing may fly them before the pilots are locked.

Six states and dates in 2022 that no earlier archive holds. Usage: world_sense_weather.py [--plan]
"""

import argparse
import datetime as dt
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from soaring_rl.world import hrrr

SITES = {
    "iowa": (42.10, -94.20),
    "missouri": (39.40, -93.40),
    "alabama": (32.45, -87.30),
    "carolina": (34.10, -80.00),
    "minnesota": (44.70, -95.20),
    "tennessee": (35.75, -89.20),
}
ARCHIVE = hrrr.OUT / "sensing-2022.npz"
DOCS = hrrr.ROOT / "docs/world/sensing"
USED = ("hrrr.npz", "world-2022.npz", "frontier-2021.npz")


def calendar():
    """16 dates per state, April to October, never a date that any earlier archive used, in any state."""
    used = set()
    for name in USED:
        used |= {dt.datetime.strptime(str(d), "%Y%m%d").date() for d in np.load(hrrr.OUT / name)["day"]}
    for j, region in enumerate(SITES):
        mine = set()
        for k in range(16):
            date = dt.date(2022, 4, 5) + dt.timedelta(days=12 * k + 2 * j)
            while date in used or date in mine:
                date += dt.timedelta(days=1)
            mine.add(date)
            yield region, date.strftime("%Y%m%d"), "sensing"


def build():
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    sys.path.insert(0, str(hrrr.ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    hrrr.REGIONS.update({k: (*v, "holdout") for k, v in SITES.items()})
    rows, grids, missing = [], [], []
    with ThreadPoolExecutor(14) as pool:
        for job, grid, status in pool.map(hrrr.region_day, calendar()):
            if grid is None or (grid == -10000).any():
                print("missing", job, status, flush=True)
                missing.append(job)
                continue
            rows.append(job)
            grids.append(grid)
            print(len(rows), job, flush=True)
    if any(sum(r == site for r, _, _ in rows) < 12 for site in SITES):
        raise ValueError("Incomplete archive. Retry before scoring.")
    region, day, split = map(np.array, zip(*rows, strict=True))
    with ARCHIVE.open("xb") as out:
        np.savez_compressed(out, region=region, day=day, split=split, names=hrrr.NAMES, hours=hrrr.HOURS, grid=np.stack(grids))
    (DOCS / "weather.json").write_text(json.dumps(dict(sites=SITES, loaded=rows, missing=missing), indent=2) + "\n")


def plan():
    old = {k: v[:2] for k, v in hrrr.REGIONS.items()}
    from world_frontier_weather import SITES as frontier

    old |= frontier
    for k, (a, b) in SITES.items():
        def km(p):
            return math.hypot(111.2 * (a - p[0]), 111.2 * math.cos(math.radians(a)) * (b - p[1]))

        name = min(old, key=lambda n: km(old[n]))
        print(k, "nearest earlier site", name, round(km(old[name])), "km")
    rows = list(calendar())
    print(len(rows), "days from", min(d for _, d, _ in rows), "to", max(d for _, d, _ in rows), "repeats", len(rows) - len(set(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", action="store_true")
    plan() if p.parse_args().plan else build()
