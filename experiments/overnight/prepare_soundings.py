"""Build frozen Florida wind profiles from a NOAA IGRA station archive."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np

STATION = "USM00072210"
ELEVATION = 13.1
GRID = [0, 150, 300, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000]


def period(day):
    if day.year != 2026:
        return None
    if 3 <= day.month <= 6:
        return "train"
    if day.month == 7:
        return "development"
    if day.month in (9, 10):
        return "transfer"
    return None


def components(direction, speed):
    angle = math.radians(direction)
    return -speed * math.sin(angle), -speed * math.cos(angle)


def process(lines):
    groups = defaultdict(list)
    for row in lines:
        z = int(row[16:21]) - ELEVATION
        deg = int(row[40:45])
        raw = int(row[46:51])
        if z < -2 or raw < 0 or (not 0 <= deg <= 360 and raw != 0):
            continue
        groups[max(0.0, z)].append(components(deg if raw else 0.0, raw / 10))
    if not groups:
        return None, "no_valid_vectors"
    z = np.array(sorted(groups))
    if z[0] > 150.0:
        return None, "lowest_above_150m"
    if z[-1] < 3000.0:
        return None, "insufficient_ceiling"
    upper = np.searchsorted(z, 3000.0)
    if np.diff(z[: upper + 1]).max(initial=0.0) > 750.0:
        return None, "gap_above_750m"
    uv = np.array([np.mean(groups[k], axis=0) for k in z])
    wind = np.column_stack([np.interp(GRID, z, uv[:, axis]) for axis in (0, 1)])
    if not np.isfinite(wind).all():
        raise ValueError("non-finite wind vector")
    return np.round(wind, 3).tolist(), "accepted"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quality", type=Path, required=True)
    a = p.parse_args()
    records = {}
    qc = []
    with ZipFile(a.archive) as z:
        if z.testzip() is not None:
            raise ValueError("archive failed checksum")
        with z.open(STATION + "-data.txt") as stream:
            while True:
                line = stream.readline()
                if not line:
                    break
                header = line.decode("ascii")
                if not header.startswith("#" + STATION):
                    raise ValueError("unexpected station or header")
                n = int(header[32:36])
                lines = [stream.readline().decode("ascii") for _ in range(n)]
                day = date(int(header[13:17]), int(header[18:20]), int(header[21:23]))
                split = period(day)
                if not split or int(header[24:26]) != 0:
                    continue
                uv, status = process(lines)
                if day.isoformat() in records:
                    raise ValueError("duplicate launch date")
                qc.append(dict(day=day.isoformat(), split=split, levels=n, status=status))
                if uv is not None:
                    records[day.isoformat()] = dict(split=split, uv_mps=uv)
    out = dict(
        station=STATION,
        station_elevation_m=ELEVATION,
        nominal_hour_utc=0,
        agl_m=GRID,
        archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        source="https://www.ncei.noaa.gov/pub/data/igra/data/data-y2d/USM00072210-data-beg2026.txt.zip",
        format="https://www.ncei.noaa.gov/pub/data/igra/data/igra2-data-format.txt",
        profiles=records,
    )
    for f in (a.out, a.quality):
        f.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
    with a.quality.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qc[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(qc)
    print(
        "accepted",
        Counter(v["split"] for v in records.values()),
        "quality",
        Counter(r["status"] for r in qc),
    )


if __name__ == "__main__":
    main()
