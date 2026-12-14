"""Public SSA Seminole Lake flight traces for local aggregate replay diagnostics.

Only aggregate tables and archive metadata belong in Git. The IGC files,
pseudonymous samples and cache are intentionally kept in ignored storage.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import time
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/flight-archive"
REPORT = ROOT / "docs/flight-archive"
DAYS = (
    "20240308",
    "20240312",
    "20240313",
    "20240314",
    "20240315",
    "20260313",
    "20260315",
    "20260317",
    "20260318",
    "20260320",
)
# Set before opening weather files. Retain all pilots on a given day in one split.
SPLITS = {
    d: ("test" if d in DAYS[-2:] else "validation" if d == DAYS[-3] else "development")
    for d in DAYS
}
WIND = ["wind_e", "wind_n"]
WX = WIND + ["pbl_m", "temp_k", "rh_pct", "cloud_pct", "heat_w_m2", "goes_cloud"]
BASE = "https://members.ssa.org/members/contestreports/contestflighttraces/"


def source(day):
    if day not in DAYS:
        raise ValueError(f"Unknown contest day {day}")
    return BASE + (
        f"Flight%20Logs_Mar{day[-2:]}.zip"
        if day.startswith("2024")
        else f"FlightLogs_2660_{day[-2:]}-Mar-2026.zip"
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(path, url, download=False):
    """Read a content-checked local file or capture it once with retrieval metadata."""
    meta = path.with_suffix(path.suffix + ".metadata.json")
    if path.exists() and meta.exists():
        data = path.read_bytes()
        headers = json.loads(meta.read_text())
        if digest(data) != headers["sha256"] or url != headers["url"]:
            raise ValueError(f"Cache mismatch {path}")
        check_pinned(headers)
        return data, headers
    if not download:
        raise FileNotFoundError(f"Missing cache {path}. Run online once with --download")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with requests.get(url, timeout=(10, 45)) as response:
                response.raise_for_status()
                data = response.content
                headers = dict(
                    url=url,
                    sha256=digest(data),
                    bytes=len(data),
                    retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    modified=response.headers.get("Last-Modified"),
                )
            break
        except requests.RequestException as exc:
            if (
                attempt == 3
                or isinstance(exc, requests.HTTPError)
                and exc.response.status_code == 404
            ):
                raise
            time.sleep(1 + attempt)
    check_pinned(headers)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    meta.write_text(json.dumps(headers, indent=2) + "\n")
    return data, headers


@lru_cache
def pinned():
    """Reference object identities and publication evidence from this run."""
    records = {}
    for name in ("weather.csv", "flights.csv"):
        path = REPORT / name
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    records[row["url"]] = (row["sha256"], row["modified"])
    return records


def check_pinned(meta):
    reference = pinned().get(meta["url"])
    if reference and (meta["sha256"], meta["modified"]) != reference:
        raise ValueError("Changed archive object or publication time, use a fresh study")


def parse_igc(blob, day, cadence=5):
    """Valid fixes at or after the sample interval. No smoothing or time interpolation."""
    if cadence < 1:
        raise ValueError("The cadence must be positive")
    text = blob.decode("latin-1")
    dates = set(re.findall(r"^H[FOP]DTE(?:DATE:)?(\d{6})", text, re.M))
    if dates != {datetime.strptime(day, "%Y%m%d").strftime("%d%m%y")}:
        return None, "date"
    rows = []
    last = -cadence
    for line in text.splitlines():
        if not line.startswith("B") or len(line) < 35 or line[24] != "A":
            continue
        try:
            hh, mm, ss = int(line[1:3]), int(line[3:5]), int(line[5:7])
            t = 3600 * hh + 60 * mm + ss
            if not line[1:14].isdigit() or not line[15:23].isdigit():
                continue
            if hh >= 24 or mm >= 60 or ss >= 60 or t < last + cadence:
                continue
            if line[14] != "N" or line[23] != "W":
                continue
            if int(line[9:14]) >= 60000 or int(line[18:23]) >= 60000:
                continue
            lat = int(line[7:9]) + int(line[9:14]) / 60000
            lon = -(int(line[15:18]) + int(line[18:23]) / 60000)
            pres, gps = int(line[25:30]), int(line[30:35])
        except ValueError:
            continue
        if 24 <= lat <= 32 and -88 <= lon <= -78 and -500 < gps < 8000:
            rows.append((t, lat, lon, gps, pres))
            last = t
    if len(rows) < 180 or rows[-1][0] - rows[0][0] < 1800:
        return None, "short"
    if abs(rows[0][1] - 28.41) > 0.3 or abs(rows[0][2] + 81.84) > 0.3:
        return None, "launch"
    a = np.asarray(rows)
    if np.ptp(a[:, 3]) < 200:
        return None, "no_gnss_height"
    return a, "accepted"


def tracks(day, download):
    blob, meta = fetch(OUT / "ssa" / f"{day}.zip", source(day), download)
    seen = set()
    counts = {}
    samples = []
    with zipfile.ZipFile(io.BytesIO(blob)) as book:
        for member in book.infolist():
            if not member.filename.lower().endswith(".igc"):
                continue
            if member.file_size > 32 * 1024**2:
                raise ValueError("Oversized IGC")
            a, status = parse_igc(book.read(member), day)
            if a is not None:
                key = digest(day.encode() + a.astype("<f8").tobytes())[:16]
                if key in seen:
                    status = "duplicate"
                else:
                    seen.add(key)
                    frame = pd.DataFrame(a[:, 1:], columns=["lat", "lon", "alt_m", "pressure_m"])
                    frame.insert(
                        0, "utc", pd.Timestamp(day, tz="UTC") + pd.to_timedelta(a[:, 0], unit="s")
                    )
                    frame.insert(0, "flight_id", key)
                    frame.insert(0, "split", SPLITS[day])
                    samples.append(frame)
            counts[status] = counts.get(status, 0) + 1
    if not samples:
        raise ValueError(f"No eligible IGC logs on {day}")
    fixes = pd.concat(samples, ignore_index=True)
    for k in WX:
        fixes[k] = np.nan
    return fixes, dict(day=day, split=SPLITS[day], fixes=len(fixes), **counts, **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--weather", action="store_true")
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    manifests = []
    merged = []
    for day in DAYS:
        fixes, meta = tracks(day, args.download)
        if args.weather:
            from flight_archive_weather import join_weather

            fixes = join_weather(day, fixes, args.download)
        manifests.append(meta)
        merged.append(fixes)
        print(day, meta["accepted"], meta["fixes"], flush=True)
    df = pd.concat(merged, ignore_index=True)
    if args.weather:
        from flight_archive_weather import summarize

        summarize(df)
    path = OUT / ("fixes.csv" if args.weather else "tracks.csv")
    temp = path.with_suffix(".part")
    df.to_csv(temp, index=False, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.8g")
    os.replace(temp, path)
    pd.DataFrame(manifests).fillna(0).to_csv(REPORT / "flights.csv", index=False)
    print(len(df), df.flight_id.nunique(), flush=True)


if __name__ == "__main__":
    main()
