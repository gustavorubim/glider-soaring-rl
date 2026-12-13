"""Measure how an eight-second recorder changes results on exactly the same flight paths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from behaviour_report import MATCHED, POLICIES, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = a.root.resolve()
    src = r / "empirical-comparison"
    fields = ("circling_pct", "revolution_s", "straight_ground_kmh")
    result = []

    def summarize(label, pairs):
        for k in fields:
            values = [
                (float(x[k]), float(y[k]))
                for x, y in pairs
                if x.get(k) not in ("", None) and y.get(k) not in ("", None)
            ]
            if not values:
                continue
            mat = np.asarray(values)
            result.append(
                dict(
                    cohort=label,
                    metric=k,
                    flights=len(mat),
                    one_second_median=float(np.median(mat[:, 0])),
                    eight_second_median=float(np.median(mat[:, 1])),
                    median_paired_delta=float(np.median(mat[:, 1] - mat[:, 0])),
                )
            )

    orig = {
        (x["day"], x["log_number"]): x
        for x in read(src / "club-flights.csv")
        if float(x["turn_deg_s"]) == 3 and float(x["fraction_native_seconds_at_one_hz"]) >= 0.90
    }
    pairs = []
    for v in read(src / "cadence.csv"):
        k = v["day"], v["log_number"]
        if k in orig and v["status"] == "accepted":
            x = orig[k]
            pairs.append(
                (
                    x,
                    {
                        f: float(x[f]) + float(v[f + "_delta"])
                        if v.get(f + "_delta") and x.get(f)
                        else None
                        for f in fields
                    },
                )
            )
    retention = {MATCHED: (len(pairs), len(orig))}
    summarize(MATCHED, pairs)
    for n, label in POLICIES.items():

        def by_key(path):
            return {
                (x["condition"], x["seed"]): x
                for x in read(path)
                if float(x["turn_deg_s"]) == 3 and x["status"] == "accepted"
            }

        left = by_key(src / (n + ".csv"))
        right = by_key(src / "coarse8" / (n + ".csv"))
        shared = left.keys() & right.keys()
        retention[label] = (len(shared), len(left))
        summarize(label, [(left[k], right[k]) for k in shared])
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / "matched-recorder-cadence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    lines = [
        "# Recorder cadence sensitivity",
        "",
        "Each pair is the same flight evaluated at its original one-second cadence and after reducing it to approximately one position every eight seconds. Only flights retained at both cadences enter each row. Field rows use the high-resolution Nitra subset. Simulated rows use separately verified replays of identical policies, weather and courses.",
        "",
        "| Cohort | Measure | Paired flights | One-second median | Eight-second median | Median paired change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    names = {
        "circling_pct": "Circling share, %",
        "revolution_s": "Revolution time, s",
        "straight_ground_kmh": "Straight ground speed, km/h",
    }
    for x in result:
        lines.append(
            f"| {x['cohort']} | {names[x['metric']]} | {x['flights']} | {x['one_second_median']:.1f} | {x['eight_second_median']:.1f} | {x['median_paired_delta']:+.1f} |"
        )
    lines.extend(
        [
            "",
            "The paired cadence filter retained "
            + ", ".join(f"{k} {n}/{total}" for k, (n, total) in retention.items())
            + ". Coarser positions can lose valid-motion time in turns. The paired differences apply to the retained subset.",
        ]
    )
    (a.out / "recorder-cadence.md").write_text("\n".join(lines) + "\n")
    doc = a.out / "flight-behaviour.md"
    link = "[Matched one-second and eight-second recorder checks](recorder-cadence.md)"
    txt = doc.read_text()
    if link not in txt:
        doc.write_text(txt + "\n" + link + "\n")
    (r / "coarse-cadence.ready.json").write_text(json.dumps(dict(rows=len(result))) + "\n")


if __name__ == "__main__":
    main()
