"""Offline 13 UTC and verification grids with a time-checked satellite cloud mask."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from xml.etree import ElementTree

import numpy as np
import requests
from flight_archive import fetch
from flight_archive_weather import cloud_points, epoch, forecast_files, release
from horizon_archive import ROOT, get_cycle

DOC = ROOT / "docs/venture"
CACHE = ROOT / "experiments/results/venture/weather"


def calendar():
    history = json.loads((ROOT / "docs/horizon/inventory.json").read_text())
    for r in history:
        if r["split"] != "test":
            yield r["day"], r["split"]
    for month in range(1, 13):
        for day in (6, 13, 18, 23, 28):
            yield f"2025{month:02d}{day:02d}", "test"


def ancillary(day, record):
    from numcodecs import blosc

    base = f"https://hrrrzarr.s3.amazonaws.com/sfc/{day}/{day}_13z_fcst.zarr"
    info = record["extra"] = dict(receipt=0, hashes={})

    def field(k):
        def get(part):
            url = f"{base}/surface/{k}/surface/{k}/{part}"
            data, m = fetch(CACHE / day / (k + part), url, download=True)
            info["receipt"] = max(info["receipt"], int(release(m, record["13"]["issue"])))
            info["hashes"][k + part] = m["sha256"]
            return data

        spec = json.loads(get(".zarray"))
        if (
            spec["chunks"] != [18, 150, 150]
            or spec["order"] != "C"
            or spec["compressor"]["id"] != "blosc"
        ):
            raise ValueError("unexpected layout")
        block = np.frombuffer(blosc.decompress(get("0.1.9")), dtype=spec["dtype"]).reshape(
            spec["chunks"]
        )
        a = block[3:10, 27:68:2, 45:86:2].astype(float)
        if not np.isfinite(a).all() or (a == spec["fill_value"]).any():
            raise ValueError("invalid terrain or solar")
        return a

    # Keep identical solar inputs across years. Some 2023 Zarr arrays only have metadata.
    day_number = datetime.strptime(day, "%Y%m%d").timetuple().tm_yday
    latitude = np.radians(28.41)
    declination = np.radians(23.44) * np.sin(2 * np.pi * (day_number - 81) / 365.25)
    hour_angle = np.radians(15 * (np.arange(17, 24) - 12) - 81.84)
    cosine = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    solar = np.maximum(0, cosine) * 1000
    elevation = field("HGT")[0]
    if info["receipt"] > record["13"]["issue"] + 14400:
        raise ValueError("late extra weather")
    return solar.round().astype("<i2"), elevation.round().astype("<i2")


def coordinates():
    import pyproj
    from numcodecs import blosc

    links = {p.name: u for p, u in forecast_files("20230202")}

    def axis(key):
        data, _ = fetch(CACHE / key, links[key], download=True)
        return np.frombuffer(blosc.decompress(data), dtype="<f8")

    x, y = axis("projection_x_coordinate"), axis("projection_y_coordinate")
    assert np.allclose(np.diff(x), 3000) and np.allclose(np.diff(y), 3000)
    # 3 x 3 satellite samples per grid center.
    xx, yy, dx, dy = np.meshgrid(x[1395:1436:2], y[177:218:2], [-2000, 0, 2000], [-2000, 0, 2000])
    proj = pyproj.Proj("+proj=lcc +lat_0=38.5 +lat_1=38.5 +lat_2=38.5 +lon_0=-97.5 +R=6371229")
    return proj((xx + dx).ravel(), (yy + dy).ravel(), inverse=True)


def satellite(day, record):
    sat = 16 if day < "20250407" else 19
    stamp = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    root = f"https://noaa-goes{sat}.s3.amazonaws.com"
    prefix = "ABI-L2-ACMC/" + stamp.strftime("%Y/%j/16/")
    listing, _ = fetch(
        CACHE / day / "listing.xml", root + "/?list-type=2&prefix=" + prefix, download=True
    )
    xml = ElementTree.fromstring(listing)
    assert xml.findtext("{*}IsTruncated") == "false"
    keys = sorted(
        k.text
        for k in xml.findall(".//{*}Key")
        if k.text.endswith(".nc") and k.text.startswith(prefix + "OR_ABI-L2-ACMC")
    )
    for key in reversed(keys):
        start = key.split("_s")[1][:11]
        if not "1630" <= start[7:] <= "1649":
            continue
        raw, m = fetch(CACHE / day / key.split("/")[-1], root + "/" + key, download=True)
        if release(m, record["13"]["issue"]) <= record["13"]["issue"] + 14400:
            record["satellite"] = dict(
                key=key, platform=sat, sha256=m["sha256"], receipt=release(m, record["13"]["issue"])
            )
            return raw
    return None


def collect(pair):
    day, split = pair
    record = dict(day=day, split=split)
    try:
        if split == "test":
            early, late = [get_cycle(day, h, record) for h in (13, 16)]
        else:
            record.update(history[day])
            early, late = [old[n][day] for n in ("forecast", "verification")]
        solar, terrain = ancillary(day, record)
        record["status"] = "ok"
    except (ValueError, RuntimeError, requests.RequestException, KeyError) as err:
        record["status"] = str(err)
        return record, None
    try:
        raw = satellite(day, record)
    except (ValueError, RuntimeError, requests.RequestException, KeyError) as err:
        record["missing_cloud"] = str(err)
        raw = None
    return record, (early, late, solar, terrain, raw)


def mask(raw, r, lon, lat):
    # netCDF is not thread-safe. Decode on the main thread only.
    import netCDF4 as nc

    missing = np.full((21, 21), -1, dtype="<i2")
    if raw is None:
        return missing
    with nc.Dataset("scan", memory=raw) as obj:
        log = r["satellite"]
        end = epoch(obj.time_coverage_end)
        log.update(end=end, receipt=max(log["receipt"], epoch(obj.date_created) + 60, end + 60))
        t = r["13"]["issue"] + 14400
        if log["receipt"] > t or not 0 <= t - end <= 2700:
            return missing
        pixels = cloud_points(obj, lon, lat, 0).reshape(21, 21, 9)
        count = np.isfinite(pixels).sum(axis=2)
        good = count >= 3
        missing[good] = np.rint(100 * np.nansum(pixels, axis=2)[good] / count[good])
    return missing


def download():
    global old, history
    sys.path.insert(0, str(ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    old = {}
    history = {r["day"]: r for r in json.loads((ROOT / "docs/horizon/inventory.json").read_text())}
    for name in ("forecast", "verification"):
        with np.load(ROOT / f"docs/horizon/{name}.npz") as data:
            old[name] = dict(zip(data["days"], data["grid"], strict=True))
    lon, lat = coordinates()
    arrays = {n: [] for n in ("forecast", "verification", "solar", "terrain", "cloud")}
    records = []
    days = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        for r, item in pool.map(collect, calendar()):
            records.append(r)
            if item is not None:
                days.append(r["day"])
                cloud = mask(item[-1], r, lon, lat)
                r["coverage"] = float((cloud >= 0).mean())
                for a, b in zip(arrays.values(), [*item[:-1], cloud], strict=True):
                    a.append(b)
            if item is None or len(records) % 10 == 0:
                print(len(records), len(days), r["status"][:100], r.get("coverage"), flush=True)
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "inventory.json").write_text(json.dumps(records, indent=1) + "\n")
    if len(days) < 90:
        raise ValueError("Insufficient coverage")
    for name, values in arrays.items():
        np.savez_compressed(DOC / f"{name}.npz", days=days, grid=values)
    print(len(days), sum(r.get("coverage", 0) > 0.5 for r in records), "with satellite", flush=True)


if __name__ == "__main__":
    download()
