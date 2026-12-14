"""Rebuild the compact public 13 UTC HRRR sample, aligned to the historical archive."""

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from flight_archive import fetch
from flight_archive_weather import forecast_files, release, rotate

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/season"
CACHE = ROOT / "experiments/results/season/weather"
VARS = ("wind_e", "wind_n", "pbl_m", "cloud_pct", "heat_w_m2")


def calendar():
    for year in [2023, 2024, 2025]:
        for month in range(1, 13):
            for d in (2, 7, 11, 19, 25):
                split = (
                    "test"
                    if year == 2025
                    else (
                        "validation"
                        if year == 2024 and d in (2, 19)
                        else "confirm"
                        if year == 2024 and d == 25
                        else "train"
                    )
                )
                yield f"{year}{month:02d}{d:02d}", split


def extract(pair):
    from numcodecs import blosc

    day, split = pair
    cycle = int(datetime.strptime(day + "13", "%Y%m%d%H").replace(tzinfo=timezone.utc).timestamp())
    urls = {p.name: u for p, u in forecast_files(day)}
    hashes = {}
    stamp = cycle

    def get(name):
        nonlocal stamp
        data, meta = fetch(CACHE / day / name, urls[name], download=True)
        stamp = max(stamp, release(meta, cycle))
        hashes[name] = meta["sha256"]
        return data

    try:
        values = {}
        # Same projected nearest cell as flight_archive_weather at 28.41 N, 81.84 W.
        lead = np.frombuffer(blosc.decompress(get("forecast_period")), dtype="<i8")
        if not np.array_equal(lead, np.arange(1, 19)):
            raise ValueError("unexpected lead times")
        for name in VARS:
            spec = json.loads(get(name + ".zarray"))
            if (
                spec["chunks"] != [18, 150, 150]
                or spec["order"] != "C"
                or spec["compressor"]["id"] != "blosc"
            ):
                raise ValueError("unexpected layout")
            raw = blosc.decompress(get(name + ".0.1.9"))
            x = (
                np.frombuffer(raw, dtype=spec["dtype"])
                .reshape(spec["chunks"])[:, 47, 65]
                .astype(float)
            )
            if not np.isfinite(x[3:10]).all() or (x[3:10] == spec["fill_value"]).any():
                raise ValueError("missing value")
            values[name] = x
        if stamp > cycle + 4 * 3600:
            raise ValueError("unavailable at 17 UTC")
        values["wind_e"], values["wind_n"] = rotate(
            values["wind_e"], values["wind_n"], -81.83812100867074
        )
        rows = [
            dict(
                day=day,
                split=split,
                hour=h,
                issue=cycle,
                receipt=int(stamp),
                **{k: round(float(v[h - 14]), 5) for k, v in values.items()},
            )
            for h in range(17, 24)
        ]
        return rows, dict(day=day, split=split, status="ok", hashes=hashes)
    except (requests.RequestException, ValueError, KeyError, RuntimeError) as err:
        return [], dict(day=day, split=split, status=str(err), hashes=hashes)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    REPORT.mkdir(exist_ok=True, parents=True)
    output = []
    log = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for rows, info in pool.map(extract, calendar()):
            output.extend(rows)
            log.append(info)
            if len(log) % 10 == 0 or (not rows and len(log) < 10):
                print(len(log), len(output) // 7, info["status"][:120], flush=True)
    (REPORT / "inventory.json").write_text(json.dumps(log, indent=1) + "\n")
    if output:
        with (REPORT / "weather.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=output[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
