"""Prepare a separate retrospective HRRR panel, without touching the original weather book."""

import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from soaring_rl.world import hrrr

ARCHIVE = hrrr.OUT / "world-2022.npz"


def calendar():
    # Disjoint dates, chosen without reference to lift, flight outcomes or pilot performance.
    for i in range(16):
        for j, site in enumerate(("florida", "georgia", "texas", "illinois")):
            day = dt.date(2022, 4, 8) + dt.timedelta(days=12 * i + 3 * j)
            yield site, day.strftime("%Y%m%d"), "confirm"


def main():
    sys.path.insert(0, str(hrrr.ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    rows, grids = [], []
    with ThreadPoolExecutor(12) as pool:
        for job, grid, status in pool.map(hrrr.region_day, calendar()):
            if grid is None or (grid == -10000).any():
                print("missing", job, status, flush=True)
                continue
            rows.append(job)
            grids.append(grid)
            print(len(rows), job, flush=True)
    if len(rows) < 48:
        raise RuntimeError("Incomplete NOAA download. Retry before scoring.")
    ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
    region, day, split = map(np.array, zip(*rows, strict=True))
    with ARCHIVE.open("xb") as out:
        np.savez_compressed(out, region=region, day=day, split=split, names=hrrr.NAMES,
                            hours=hrrr.HOURS, grid=np.stack(grids))


if __name__ == "__main__":
    main()
