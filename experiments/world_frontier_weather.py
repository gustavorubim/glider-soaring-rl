"""A geographically and temporally disjoint HRRR archive, never used during fitting."""

import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from soaring_rl.world import hrrr

SITES = {
    "nebraska": (40.92, -98.30),
    "mississippi": (33.43, -90.94),
    "indiana": (40.52, -86.50),
    "oklahoma": (36.37, -97.79),
    "ohio": (40.61, -83.30),
    "arkansas": (34.48, -91.51),
}
ARCHIVE = hrrr.OUT / "frontier-2021.npz"
DOCS = hrrr.ROOT / "docs/world/frontier"


def calendar():
    for k in range(16):
        for j, region in enumerate(SITES):
            date = dt.date(2021, 4, 4) + dt.timedelta(days=12 * k + 2 * j)
            yield region, date.strftime("%Y%m%d"), "frontier"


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
    DOCS.mkdir(parents=True, exist_ok=True)
    ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
    with ARCHIVE.open("xb") as out:
        np.savez_compressed(
            out,
            region=region,
            day=day,
            split=split,
            names=hrrr.NAMES,
            hours=hrrr.HOURS,
            grid=np.stack(grids),
        )
    (DOCS / "weather.json").write_text(
        json.dumps(dict(sites=SITES, loaded=rows, missing=missing), indent=2) + "\n"
    )


if __name__ == "__main__":
    build()
