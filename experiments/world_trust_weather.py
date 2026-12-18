"""Reserve unused HRRR dates about six days from each site's previous sample."""

import datetime as dt
import sys

import numpy as np
import world_sense_weather as archive
from world_thermal_weather import SITES

from soaring_rl.world import hrrr

FILE = hrrr.OUT / "trust-2019.npz"
DOCS = hrrr.ROOT / "docs/world/trust"


def calendar():
    used = set()
    for name in (
        *archive.USED,
        "sensing-2022.npz",
        "thermal-2021.npz",
        "visual-2020.npz",
        "routes-2019.npz",
    ):
        with np.load(hrrr.OUT / name) as z:
            used.update(z["day"].astype(str))
    for k in range(16):
        for j, site in enumerate(SITES):
            day = dt.date(2019, 4, 2) + dt.timedelta(days=12 * k + 2 * ((j + 3) % 6))
            key = day.strftime("%Y%m%d")
            if key in used:
                raise ValueError(key)
            used.add(key)
            yield site, key, "trust"


if __name__ == "__main__":
    if "--plan" in sys.argv:
        print(*list(calendar())[::6])
    else:
        archive.SITES, archive.ARCHIVE, archive.DOCS, archive.calendar = SITES, FILE, DOCS, calendar
        archive.build()
