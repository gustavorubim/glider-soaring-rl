"""Measure recorded club-class flights and anonymized NetCoupe cross-country summaries."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from track_statistics import igc_points, track_metrics

ARCHIVES = {
    "2012-04-07": "247",
    "2012-04-08": "248",
    "2012-04-09": "249",
    "2012-04-10": "24A",
    "2012-04-11": "24B",
    "2012-04-13": "24D",
}
THRESHOLDS = (2.0, 3.0, 4.0)
NETCOUPE_SHA = "29b60ae25013305078056c3b63e7986996f8dab7a323b75e77d280ac05ec91c5"


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as output:
        wr = csv.DictWriter(
            output, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        wr.writeheader()
        wr.writerows(rows)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def netcoupe(source):
    if file_sha(source) != NETCOUPE_SHA:
        raise ValueError("anonymized source differs from the verified release")
    bands = [(50, 100), (100, 150), (150, 200), (200, 300)]
    groups = {b: [] for b in bands}
    total = 0
    france = 0
    with source.open() as f:
        for row in csv.DictReader(f):
            total += 1
            if row["country"] != "FR":
                continue
            france += 1
            km, v, seconds = (
                float(row[k]) for k in ("distance_parcourue", "vitesse_vol", "durée_vol")
            )
            if seconds <= 0 or abs(3600 * km / seconds - v) > 0.02:
                raise ValueError("distance, published speed and elapsed-second units disagree")
            for band in bands:
                if band[0] <= km < band[1]:
                    groups[band].append(v)
                    break
    if total != 395694:
        raise ValueError("unexpected NetCoupe population")
    return dict(
        total=total,
        france=france,
        sha256=NETCOUPE_SHA,
        bands=[
            dict(
                lower_km=b[0],
                upper_km=b[1],
                flights=len(v),
                q25_median_q75_kmh=np.percentile(v, [25, 50, 75]).tolist(),
            )
            for b, v in groups.items()
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    rows = []
    archives = []
    quality = []
    cadence = []
    for day, label in ARCHIVES.items():
        path = a.sources / (label + "_CLUB.ZIP")
        archive = dict(
            day=day,
            filename=path.name,
            sha256=file_sha(path),
            url="https://www.pribinacup.sk/2012/loggers/club/" + path.name,
        )
        counts = Counter()
        with ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("invalid organizer archive")
            names = sorted(n for n in z.namelist() if n.lower().endswith(".igc"))
            for index, n in enumerate(names, 1):
                body = z.read(n)
                lines = body.splitlines()
                date = next(
                    (
                        line[5:11].decode("ascii", "ignore")
                        for line in lines
                        if line.startswith(b"HFDTE")
                    ),
                    "",
                )
                expected = day[8:] + day[5:7] + day[2:4]
                track_hash = hashlib.sha256(
                    b"\n".join(line for line in lines if line.startswith(b"B"))
                ).hexdigest()
                if date != expected:
                    counts["date mismatch"] += 1
                    continue
                if track_hash in seen:
                    counts["duplicate fixes"] += 1
                    continue
                seen.add(track_hash)
                pts, alt = igc_points(body)
                for threshold in THRESHOLDS:
                    metrics, reason = track_metrics(pts, threshold)
                    if threshold == 3:
                        counts[reason] += 1
                    if metrics:
                        median_fix = float(np.median(np.diff(pts[:, 0])))
                        if threshold == 3 and median_fix <= 5:
                            bins = np.floor((pts[:, 0] - pts[0, 0]) / 8)
                            thin = pts[np.r_[True, np.diff(bins) > 0]]
                            resampled, coarse_status = track_metrics(thin, threshold)
                            result = dict(day=day, log_number=index, status=coarse_status)
                            if resampled:
                                for key in ("circling_pct", "revolution_s", "straight_ground_kmh"):
                                    if resampled[key] is not None and metrics[key] is not None:
                                        result[key + "_delta"] = resampled[key] - metrics[key]
                            cadence.append(result)
                        rows.append(
                            dict(
                                day=day,
                                log_number=index,
                                turn_deg_s=threshold,
                                altitude_source=alt,
                                median_fix_s=median_fix,
                                **metrics,
                            )
                        )
            archive["flight_files"] = len(names)
        archives.append(archive)
        quality.extend(dict(day=day, status=k, logs=v) for k, v in counts.items())
    write(a.out / "club-flights.csv", rows)
    write(a.out / "quality.csv", quality)
    write(a.out / "cadence.csv", cadence)
    result = dict(archives=archives, netcoupe=netcoupe(a.sources / "netcoupe.csv"))
    (a.out / "sources.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "archives",
        len(archives),
        "files",
        sum(a["flight_files"] for a in archives),
        "accepted",
        sum(r["turn_deg_s"] == 3 for r in rows),
    )


if __name__ == "__main__":
    main()
