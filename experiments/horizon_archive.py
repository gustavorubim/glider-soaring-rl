"""Pack two HRRR cycles over a 120 km Florida square for offline simulations."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import requests
from flight_archive import fetch
from flight_archive_weather import forecast_files, release, rotate
from season_weather import CACHE, ROOT, VARS

DOC = ROOT / "docs/horizon"
RAW = ROOT / "experiments/results/horizon/weather"
SCALE = np.asarray([100, 100, 1, 10, 10])
LONGITUDE = -81.83812100867074


def dates():
    import csv

    with (ROOT / "docs/season/offers.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["split"] in ("train", "validation", "confirm") and r["launch"] == "1":
                yield r["day"], r["split"]
    for month in range(1, 13):
        for d in (4, 9, 14, 21, 27):
            yield f"2025{month:02}{d:02}", "test"


def get_cycle(day, hour, record):
    from numcodecs import blosc

    root = CACHE / day if hour == 13 and day[:4] != "2025" else RAW / day / str(hour)
    links = {p.name: url.replace("_13z_", "_" + str(hour) + "z_") for p, url in forecast_files(day)}
    issue = int(
        datetime.strptime(day, "%Y%m%d").replace(hour=hour, tzinfo=timezone.utc).timestamp()
    )
    log = record[str(hour)] = dict(issue=issue, receipt=issue, hashes={})

    def get(key):
        data, meta = fetch(root / key, links[key], download=True)
        log["receipt"] = max(log["receipt"], int(release(meta, issue)))
        log["hashes"][key] = meta["sha256"]
        return data

    if not np.array_equal(
        np.frombuffer(blosc.decompress(get("forecast_period")), dtype="<i8"), np.arange(1, 19)
    ):
        raise ValueError("lead mismatch")
    fields = []
    for name in VARS:
        spec = json.loads(get(name + ".zarray"))
        if (
            spec["chunks"] != [18, 150, 150]
            or spec["order"] != "C"
            or spec["compressor"]["id"] != "blosc"
        ):
            raise ValueError("unexpected layout")
        raw = blosc.decompress(get(name + ".0.1.9"))
        block = np.frombuffer(raw, dtype=spec["dtype"]).reshape(spec["chunks"])
        a = block[16 - hour : 23 - hour, 27:68:2, 45:86:2].astype(float)
        if not np.isfinite(a).all() or (a == spec["fill_value"]).any():
            raise ValueError("invalid value")
        fields.append(a)
    if hour == 13 and log["receipt"] > issue + 14400:
        raise ValueError("late planning cycle")
    fields[:2] = rotate(*fields[:2], LONGITUDE)
    x = np.rint(np.stack(fields, axis=-1) * SCALE)
    if abs(x).max() > 32767:
        raise ValueError("packing overflow")
    return x.astype("<i2")


def acquire(pair):
    day, split = pair
    record = {"day": day, "split": split}
    try:
        early = get_cycle(day, 13, record)
        late = get_cycle(day, 16, record)
        record["status"] = "ok"
        return record, (early, late)
    except (ValueError, RuntimeError, requests.RequestException, KeyError) as err:
        record["status"] = str(err)
        return record, None


def download():
    sys.path.insert(0, str(ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    DOC.mkdir(parents=True, exist_ok=True)
    days, records = [], []
    early, late = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r, pair in pool.map(acquire, dates()):
            records.append(r)
            if pair is not None:
                days.append(r["day"])
                early.append(pair[0])
                late.append(pair[1])
            if pair is None or len(records) % 10 == 0:
                print(len(records), len(days), r["day"], r["status"][:120], flush=True)
    if len(days) < 80:
        raise RuntimeError("insufficient weather coverage")
    (DOC / "inventory.json").write_text(json.dumps(records, indent=1) + "\n")
    for name, grid in [("forecast", early), ("verification", late)]:
        np.savez_compressed(DOC / f"{name}.npz", days=days, grid=grid)


if __name__ == "__main__":
    download()
