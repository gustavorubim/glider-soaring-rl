"""Compare field records with the final pilots on a fixed subset of the sealed shifted courses."""

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from behaviour_report import METRICS, quartiles  # noqa: E402

from overnight.lab import digest, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.qualify import table  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()

    def wait_for(test):
        while not test():
            if not a.wait:
                raise ValueError("waiting for locked comparison evidence")
            if (root / "STOP").exists():
                raise SystemExit(0)
            time.sleep(20)

    wait_for(lambda: (root / "locked.json").exists())
    select = json.loads((root / "locked.json").read_text())["candidate"]
    speed = json.loads((root / "speed-nomination.json").read_text())["candidate"]
    reg = json.loads((root / "state.json").read_text())["registry"]
    labels = {
        "cap": "Capped reference",
        select["name"]: "Locked general candidate",
        speed["name"]: "Frozen speed candidate",
    }
    if select["name"] == speed["name"]:
        labels[select["name"]] = "General and speed candidate"
    models = {n: reg[n] for n in labels}
    count = len(cases("general"))
    engine = root / "snapshots/audit_v1"
    sub = root / "locked-field-replays"
    sub.mkdir(parents=True, exist_ok=True)

    def run_one(n):
        c = models[n]

        def ready():
            return (
                sum(
                    json.loads(f.read_text())["episodes"]
                    for f in (root / "bench").glob("general-*/" + n + ".json")
                )
                >= count
            )

        wait_for(ready)
        rows = table(root, "general", c)
        ref = sub / (n + ".csv")
        with ref.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        save(
            ref.with_suffix(".json"),
            dict(
                result_sha256=digest(ref),
                identity=dict(
                    panel="general",
                    engine=str(engine),
                    model=c["sha256"],
                    config=c["config_sha256"],
                ),
            ),
        )
        dest = sub / (n + "-behaviour.csv")
        with (sub / (n + ".log")).open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(EXP / "overnight/simulated_tracks.py"),
                    "--root",
                    str(root),
                    "--engine",
                    str(engine),
                    "--policy",
                    n,
                    "--panel",
                    "general",
                    "--per-condition",
                    "5",
                    "--reference",
                    str(ref),
                    "--out",
                    str(dest),
                ],
                check=True,
                stdout=log,
                stderr=log,
            )
        data = read_rows(dest)
        if len(data) != 105:
            raise ValueError("expected three detector thresholds on 35 shifted flights")
        return n, data

    with ThreadPoolExecutor(a.jobs) as pool:
        all_data = dict(pool.map(run_one, models))
    measured = [
        x
        for x in read_rows(out / "club-track-measures.csv")
        if float(x["turn_deg_s"]) == 3 and float(x["fraction_native_seconds_at_one_hz"]) >= 0.90
    ]
    selected = {
        n: [v for v in rows if float(v["turn_deg_s"]) == 3 and v["status"] == "accepted"]
        for n, rows in all_data.items()
    }
    common = set.intersection(
        *[{(v["condition"], v["seed"]) for v in rows} for rows in selected.values()]
    )
    report = dict(
        field={m: quartiles(measured, m) for m in METRICS},
        simulated={n: {m: quartiles(rows, m) for m in METRICS} for n, rows in selected.items()},
        matched_tasks=len(common),
        matched={
            n: {
                m: quartiles([v for v in rows if (v["condition"], v["seed"]) in common], m)
                for m in METRICS
            }
            for n, rows in selected.items()
        },
    )
    save(out / "locked-flight-behaviour.json", report)
    flat = [r for rows in all_data.values() for r in rows]
    with (out / "locked-field-replays.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in flat for k in row)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(flat)
    lines = [
        "# Recorded and locked-policy flying",
        "",
        "The first five seeds in each of the seven shifted task families were fixed before model lock. Every replay reproduced its sealed outcome. The same one-second acquisition and GPS-derived estimator are used for the field comparison. The table gives medians over eligible tracks.",
        "",
        "| Cohort | Eligible tracks | Time circling, % | Revolution, s | Rising-circle climb, m/s | Straight ground speed, km/h |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, stats, den in [
        ("Nitra one-second recordings", report["field"], 187),
        *[(labels[n], stats, 35) for n, stats in report["simulated"].items()],
    ]:
        values = [
            stats[k]["q25_median_q75"]
            for k in ("circling_pct", "revolution_s", "rising_circle_mps", "straight_ground_kmh")
        ]
        lines.append(
            f"| {label} | {stats['circling_pct']['n']}/{den} | "
            + " | ".join("—" if v is None else f"{v[1]:.1f}" for v in values)
            + " |"
        )
    lines += [
        "",
        f"The simulation-only common cohort contains {len(common)} identical eligible scenarios. The competition logs and simulated tasks differ in aircraft, weather, terrain and mission. [All distributions and common-task sensitivity](locked-flight-behaviour.json) · [Field study and cadence checks](flight-behaviour.md)",
    ]
    (out / "locked-flight-behaviour.md").write_text("\n".join(lines) + "\n")
    save(
        root / "locked-behaviour.ready.json",
        dict(policies=len(models), verified_flights=35 * len(models)),
    )


if __name__ == "__main__":
    main()
