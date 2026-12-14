"""Point-in-time joins of HRRR Zarr forecasts and GOES-East cloud masks to IGC fixes."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from flight_archive import DAYS, OUT, REPORT, SPLITS, WX, fetch

FIELDS = dict(
    wind_e="925mb/UGRD",
    wind_n="925mb/VGRD",
    pbl_m="surface/HPBL",
    temp_k="2m_above_ground/TMP",
    rh_pct="2m_above_ground/RH",
    cloud_pct="entire_atmosphere/TCDC",
    heat_w_m2="surface/SHTFL",
)
HRRR_CYCLE = 13
HRRR_TILES = [(0, 9), (1, 9)]
LATENCY = 60
GOES_TTL = 2700
WXROOT = OUT / "weather"


def forecast_files(day):
    root = f"https://hrrrzarr.s3.amazonaws.com/sfc/{day}/{day}_{HRRR_CYCLE:02d}z_fcst.zarr"
    for name, field in FIELDS.items():
        for part in (".zarray", *(f"0.{i}.{j}" for i, j in HRRR_TILES)):
            yield (
                WXROOT / day / f"{name}{part if part.startswith('.') else '.' + part}",
                f"{root}/{field}/{field}/{part}",
            )
    for key in ("forecast_period", "projection_x_coordinate", "projection_y_coordinate"):
        yield WXROOT / day / key, f"{root}/{FIELDS['wind_e']}/{key}/0"


def scans(day, download):
    sat = "16" if day.startswith("2024") else "19"
    root = f"https://noaa-goes{sat}.s3.amazonaws.com"
    for h in range(15, 23):
        prefix = f"ABI-L2-ACMC/{pd.Timestamp(day).strftime('%Y/%j')}/{h:02d}/"
        listing, _ = fetch(
            WXROOT / day / f"listing-{h}.xml", f"{root}/?list-type=2&prefix={prefix}", download
        )
        xml = ElementTree.fromstring(listing)
        if xml.findtext("{*}IsTruncated") != "false":
            raise ValueError("Incomplete inventory")
        files = sorted(
            k.text
            for k in xml.findall(".//{*}Key")
            if k.text.startswith(prefix + "OR_ABI-L2-ACMC") and k.text.endswith(".nc")
        )
        for slot in [0, 30]:
            keys = [k for k in files if slot <= int(k.split("_s")[-1][9:11]) < slot + 30]
            if keys:
                key = keys[0]
                yield WXROOT / day / Path(key).name, f"{root}/{key}"


def acquire(day):
    def get(pair):
        return fetch(*pair, download=True)[1]["bytes"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        total = sum(pool.map(get, list(forecast_files(day)) + list(scans(day, True))))
    print(day, total, flush=True)


def epoch(value):
    return pd.Timestamp(value).timestamp()


def release(meta, *requirements):
    # S3 Last-Modified is an archive timestamp, not a measured cockpit delivery.
    if not meta["modified"]:
        raise ValueError("Cannot bound publication")
    return max(parsedate_to_datetime(meta["modified"]).timestamp(), *requirements) + LATENCY


def asof_issued(leads, data, elapsed, delivered):
    """Interpolate forecasts after receipt, including their future valid times."""
    if len(leads) < 2 or not np.all(np.diff(leads) > 0):
        raise ValueError("Unordered forecast")
    if data.shape != (len(leads), len(elapsed)):
        raise ValueError("Wrong point count")
    right = np.searchsorted(leads, elapsed, side="left").clip(1, len(leads) - 1)
    left = right - 1
    f = (elapsed - leads[left]) / (leads[right] - leads[left])
    rows = np.arange(len(elapsed))
    a, b = data[left, rows], data[right, rows]
    z = np.where(f == 0, a, np.where(f == 1, b, a + (b - a) * f))
    return np.where((elapsed >= delivered) & (f >= 0) & (f <= 1), z, np.nan)


def rotate(u, v, lon):
    # Convert Lambert grid vectors to geographic east/north at a grid location.
    gamma = np.radians(lon + 97.5) * math.sin(math.radians(38.5))
    return u * np.cos(gamma) + v * np.sin(gamma), v * np.cos(gamma) - u * np.sin(gamma)


def join_hrrr(day, df, times, download, inventory):
    import pyproj
    from numcodecs import blosc

    cycle = epoch(pd.Timestamp(day, tz="UTC")) + HRRR_CYCLE * 3600
    entries = {path.name: fetch(path, url, download) for path, url in forecast_files(day)}

    def axis(key, dtype):
        return np.frombuffer(blosc.decompress(entries[key][0]), dtype=dtype)

    leads = axis("forecast_period", "<i8") * 3600
    x = axis("projection_x_coordinate", "<f8")
    y = axis("projection_y_coordinate", "<f8")
    if not np.allclose(np.diff(x), 3000) or not np.allclose(np.diff(y), 3000):
        raise ValueError("Unexpected HRRR grid")
    proj = pyproj.Proj("+proj=lcc +lat_0=38.5 +lat_1=38.5 +lat_2=38.5 +lon_0=-97.5 +R=6371229")
    px, py = proj(df.lon.to_numpy(), df.lat.to_numpy())
    ix = np.rint((px - x[0]) / 3000).astype(int)
    iy = np.rint((py - y[0]) / 3000).astype(int)
    coords = ["forecast_period", "projection_x_coordinate", "projection_y_coordinate"]
    coord_release = max(release(entries[k][1], cycle) for k in coords)
    for k in coords:
        inventory.append(dict(variable=k, **entries[k][1]))
    df["forecast_issue_unix"] = int(cycle)
    receipt = {}
    for name in FIELDS:
        layout, meta = entries[f"{name}.zarray"]
        inventory.append(dict(variable=f"{name}.schema", **meta))
        spec = json.loads(layout)
        if (
            spec["chunks"] != [len(leads), 150, 150]
            or spec["order"] != "C"
            or spec["compressor"]["id"] != "blosc"
        ):
            raise ValueError("Changed HRRR chunk layout")
        stamps = np.full(len(df), np.nan)
        values = np.full(len(df), np.nan)
        for ty, tx in HRRR_TILES:
            raw, tile = entries[f"{name}.0.{ty}.{tx}"]
            receipt_time = max(coord_release, release(meta, cycle), release(tile, cycle))
            inventory.append(dict(variable=name, receipt_unix=receipt_time, **tile))
            a = np.frombuffer(blosc.decompress(raw), dtype=spec["dtype"]).reshape(spec["chunks"])
            take = (ix // 150 == tx) & (iy // 150 == ty)
            if not take.any():
                continue
            samples = a[:, iy[take] % 150, ix[take] % 150].astype("f4")
            samples[samples == spec.get("fill_value")] = np.nan
            eligible = take & (times >= receipt_time)
            stamps[eligible] = receipt_time
            values[take] = asof_issued(leads, samples, times[take] - cycle, receipt_time - cycle)
        receipt[name] = stamps
        df[name] = values
    # Grid-relative wind components must be delivered together.
    grid_lon, _ = proj(x[ix.clip(0, len(x) - 1)], y[iy.clip(0, len(y) - 1)], inverse=True)
    df["wind_e"], df["wind_n"] = rotate(df.wind_e.to_numpy(), df.wind_n.to_numpy(), grid_lon)
    for name in ["pbl_m", "temp_k", "rh_pct", "cloud_pct", "heat_w_m2"]:
        df[f"{name}_age_s"] = np.where(df[name].notna(), times - receipt[name], np.nan)
    df["wind_age_s"] = np.where(
        df.wind_e.notna(), times - np.maximum(receipt["wind_e"], receipt["wind_n"]), np.nan
    )


def scan_angles(lon, lat, height, a, b, h, origin):
    """Geodetic position to GOES ABI fixed-grid scan angles, including height."""
    phi, azimuth = np.radians(lat), np.radians(lon - origin)
    radial = a / np.sqrt(1 - (1 - (b / a) ** 2) * np.sin(phi) ** 2)
    x = (radial + height) * np.cos(phi) * np.cos(azimuth)
    y = (radial + height) * np.cos(phi) * np.sin(azimuth)
    z = (radial * (b / a) ** 2 + height) * np.sin(phi)
    dx = h + a - x
    return np.arcsin(y / np.sqrt(dx * dx + y * y + z * z)), np.arctan2(z, dx)


def observation_index(times, delivered, sampled, ttl):
    """Most recent measured frame delivered by decision time, no extrapolation."""
    if np.any(delivered < sampled):
        raise ValueError("Noncausal scan")
    if len(delivered) == 0:
        return np.full(len(times), -1)
    ix = np.full(len(times), -1)
    for i in np.argsort(sampled):
        available = (times >= delivered[i]) & (times - sampled[i] <= ttl)
        ix[available] = i
    return ix


def join_goes(day, df, times, download, inventory):
    import netCDF4 as nc

    masks = []
    for path, url in scans(day, download):
        data, meta = fetch(path, url, download)
        with nc.Dataset("cloud", memory=data) as obj:
            end = epoch(obj.time_coverage_end)
            created = epoch(obj.date_created)
            at = release(meta, end, created)
            inventory.append(
                dict(
                    variable="goes_cloud",
                    receipt_unix=at,
                    scan_end_unix=end,
                    creation_unix=created,
                    **meta,
                )
            )
            masks.append((path, end, at))
    selected = observation_index(
        times, np.array([m[2] for m in masks]), np.array([m[1] for m in masks]), GOES_TTL
    )
    out = {
        k: np.full(len(df), np.nan)
        for k in (
            "goes_cloud",
            "goes_cloud_1500m",
            "goes_scan_age_s",
            "goes_delivery_age_s",
            "goes_change",
        )
    }
    # Scan-to-scan change uses the current location in the previous available image.
    for i, (path, end, at) in enumerate(masks):
        take = selected == i
        if not take.any():
            continue
        lat, lon = df.lat.to_numpy()[take], df.lon.to_numpy()[take]
        out["goes_scan_age_s"][take] = times[take] - end
        out["goes_delivery_age_s"][take] = times[take] - at
        with nc.Dataset(str(path)) as obj:
            out["goes_cloud"][take] = cloud_points(obj, lon, lat, 0)
            out["goes_cloud_1500m"][take] = cloud_points(obj, lon, lat, 1500)
        if i and masks[i - 1][2] <= at and 0 < end - masks[i - 1][1] <= GOES_TTL:
            with nc.Dataset(str(masks[i - 1][0])) as prev:
                out["goes_change"][take] = out["goes_cloud"][take] - cloud_points(prev, lon, lat, 0)
    for k, data in out.items():
        df[k] = data


def cloud_points(obj, lon, lat, height):
    proj = obj["goes_imager_projection"]
    if proj.sweep_angle_axis != "x":
        raise ValueError("Unsupported scan convention")
    x, y = scan_angles(
        lon,
        lat,
        height,
        proj.semi_major_axis,
        proj.semi_minor_axis,
        proj.perspective_point_height,
        proj.longitude_of_projection_origin,
    )

    def idx(angles, name):
        grid = np.array(obj[name][:], dtype=float)
        return np.rint((angles - grid[0]) * (len(grid) - 1) / (grid[-1] - grid[0])).astype(int)

    ix, iy = idx(x, "x"), idx(y, "y")
    good = (ix >= 0) & (ix < len(obj["x"])) & (iy >= 0) & (iy < len(obj["y"]))
    if not good.all():
        raise ValueError("Point outside ABI domain")
    region = np.s_[iy.min() : iy.max() + 1, ix.min() : ix.max() + 1]
    pix = iy - iy.min(), ix - ix.min()
    cloud = obj["BCM"][region].filled(255)[pix]
    quality = obj["DQF"][region].filled(255)[pix]
    return np.where((quality == 0) & np.isin(cloud, [0, 1]), cloud, np.nan)


def join_weather(day, fixes, download=False):
    launch = pd.DataFrame(
        dict(
            utc=pd.date_range(
                pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=15), periods=8, freq="h"
            ),
            lat=28.41,
            lon=-81.84,
            flight_id="reference",
            split=SPLITS[day],
        )
    )
    df = pd.concat([fixes, launch], ignore_index=True)
    times = (df.utc - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    inventory = []
    join_hrrr(day, df, times, download, inventory)
    join_goes(day, df, times, download, inventory)
    pd.DataFrame(inventory).to_csv(WXROOT / day / "manifest.csv", index=False)
    df.iloc[len(fixes) :].to_csv(
        WXROOT / day / "launch.csv", date_format="%Y-%m-%dT%H:%M:%SZ", index=False
    )
    return df.iloc[: len(fixes)].copy()


def summarize(df):
    out = []
    for day, g in df.groupby(df.utc.dt.strftime("%Y%m%d")):
        out.append(
            dict(
                day=day,
                split=SPLITS[day],
                flights=g.flight_id.nunique(),
                fixes=len(g),
                hrrr_n=int(g[WX[:-1]].notna().all(axis=1).sum()),
                goes_n=int(g.goes_cloud.count()),
                joint_n=int(g[WX].notna().all(axis=1).sum()),
                **{k: round(g[k].mean(), 3) for k in WX},
                goes_age_median_s=g.goes_scan_age_s.median(),
            )
        )
    pd.DataFrame(out).to_csv(REPORT / "coverage.csv", index=False)
    pd.concat([pd.read_csv(WXROOT / d / "manifest.csv") for d in DAYS]).to_csv(
        REPORT / "weather.csv", index=False
    )
    pd.concat([pd.read_csv(WXROOT / d / "launch.csv") for d in DAYS]).to_csv(
        OUT / "launch.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--days", nargs="+", choices=DAYS, default=list(DAYS))
    for d in p.parse_args().days:
        acquire(d)
