"""Build a disjoint HRRR test calendar. No flights here."""

import datetime as dt
import sys

import numpy as np
import world_sense_weather as archive

from soaring_rl.world import hrrr

SITES = {
    "wisconsin": (44.15, -89.55),
    "dakota_n": (46.70, -97.30),
    "dakota_s": (44.44, -98.25),
    "louisiana": (31.31, -92.45),
    "michigan": (43.48, -84.35),
    "kentucky": (37.02, -87.25),
}
FILE = hrrr.OUT / "thermal-2021.npz"
DOCS = hrrr.ROOT / "docs/world/thermal"


def calendar():
    taken = set()
    for filename in (*archive.USED, "sensing-2022.npz"):
        with np.load(hrrr.OUT / filename) as z:
            taken.update(z["day"].astype(str))
    for k in range(16):
        for j, name in enumerate(SITES):
            day = dt.date(2021, 4, 1) + dt.timedelta(days=12 * k + 2 * j)
            while day.strftime("%Y%m%d") in taken:
                day += dt.timedelta(days=1)
            key = day.strftime("%Y%m%d")
            taken.add(key)
            yield name, key, "thermal"


if __name__ == "__main__":
    if "--plan" in sys.argv:
        print(*list(calendar())[::6])
    else:
        archive.SITES, archive.ARCHIVE, archive.DOCS, archive.calendar = SITES, FILE, DOCS, calendar
        archive.build()
