"""Verify and summarize the physical energy sources of final policies under measured shear."""

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, read_rows, save  # noqa: E402


def summary(rows):
    null = [x for x in rows if x["condition"] == "no_lift_measured_wind"]
    real = [x for x in rows if x["condition"] != "no_lift_measured_wind"]
    if len(null) != 29 or len({x["sounding_day"] for x in null}) != 29:
        raise ValueError("incomplete July no-lift control")
    if any(float(x["thermal_gain_m"]) != 0 or float(x["vertical_gust_gain_m"]) != 0 for x in null):
        raise ValueError("an external vertical source entered the no-lift control")

    def describe(group):
        if not group:
            return {}
        return dict(
            n=len(group),
            finishes=sum(x["outcome"] == "finished" for x in group),
            landouts=sum(x["outcome"] == "landed_out" for x in group),
            timeouts=sum(x["outcome"] == "timeout" for x in group),
            max_progress=max(float(x["progress"]) for x in group),
            mean_horizontal_work_m=mean(float(x["horizontal_wind_work_m"]) for x in group),
            maximum_horizontal_work_m=max(float(x["horizontal_wind_work_m"]) for x in group),
            mean_thermal_m=mean(float(x["thermal_gain_m"]) for x in group),
            mean_vertical_gust_m=mean(float(x["vertical_gust_gain_m"]) for x in group),
            mean_drag_m=mean(float(x["drag_loss_m"]) for x in group),
            max_running_residual_m=max(float(x["max_running_residual_m"]) for x in group),
        )

    return dict(no_lift=describe(null), unchanged_changing_sky=describe(real))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--locked", action="store_true")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.locked:
        while not (r / "locked.json").exists():
            if not a.wait:
                raise ValueError("primary model lock required")
            if (r / "STOP").exists():
                return
            time.sleep(20)
        primary = json.loads((r / "locked.json").read_text())["candidate"]
        speed = json.loads((r / "speed-nomination.json").read_text())["candidate"]
        reg = json.loads((r / "state.json").read_text())["registry"]
        names = list(dict.fromkeys(["cap", speed["name"], primary["name"]]))
        source = r / "locked-wind-energy"
        source.mkdir(exist_ok=True)

        def replay(n):
            csvfile = source / (n + ".csv")
            with (source / (n + ".log")).open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(EXP / "overnight/energy_sources.py"),
                        "--root",
                        str(r),
                        "--engine",
                        str(r / "snapshots/sounding_v1"),
                        "--policy",
                        n,
                        "--out",
                        str(csvfile),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            receipt = json.loads(csvfile.with_suffix(".json").read_text())
            if receipt["model_sha256"] != reg[n]["sha256"] or receipt["sha256"] != digest(csvfile):
                raise ValueError("wind-energy receipt mismatch")

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(replay, names))
        stage = "locked"
    else:
        source = r / "wind-energy"
        stage = "development"
        names = [
            "pitch_cycle",
            "cap",
            "control.s711.k375000",
            "windtrial_sonde_log_mix.s7601.k125000",
            "divert_ppo.s2602.k250000",
        ]
    box = {n: read_rows(source / (n + ".csv")) for n in names}
    report = {n: summary(v) for n, v in box.items()}
    rows = [v for flights in box.values() for v in flights]
    with (out / (stage + "-wind-energy-episodes.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(out / (stage + "-wind-energy.json"), report)
    lines = [
        "# Horizontal wind and flight energy",
        "",
        "The test removes thermals and all gusts and retains each of 29 measured July wind profiles. Rows share dates. Courses are 100–140 km. The ledger independently accumulates energy height from modeled drag, thermal lift, vertical gusts and the change in local horizontal wind. The signed horizontal term can be positive or negative. All quantities below are metres of energy height.",
        "",
        "| Pilot | No-lift finishes | Landouts | Mean signed wind work | Largest signed wind input | Mean drag loss | Maximum running ledger error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n, v in report.items():
        x = v["no_lift"]
        lines.append(
            f"| {n} | {x['finishes']}/{x['n']} | {x['landouts']} | {x['mean_horizontal_work_m']:.1f} | {x['maximum_horizontal_work_m']:.1f} | {x['mean_drag_m']:.1f} | {x['max_running_residual_m']:.2e} |"
        )
    if not a.locked:
        lines += [
            "",
            "The pitch-cycling control alternates full opposing speed commands every 15 seconds while steering toward the next waypoint. The other rows use their trained policy and the shared final-glide controller.",
        ]
    lines += [
        "",
        "Eight ordinary changing-sky development flights per learned pilot were also replayed with the ledger and reproduced their physical endpoints. The accompanying CSV separates thermal lift, vertical gusts, wind shear and aerodynamic loss for each flight. This tests the implemented energy balance under these conditions.",
        "",
        f"[Per-flight ledger]({stage}-wind-energy-episodes.csv) · [Full summary]({stage}-wind-energy.json)",
    ]
    (out / (stage + "-wind-energy.md")).write_text("\n".join(lines) + "\n")
    unexpected = {
        n: v["no_lift"]
        for n, v in report.items()
        if v["no_lift"]["landouts"] != 29 or v["no_lift"]["max_running_residual_m"] > 1e-5
    }
    if unexpected:
        save(r / ("wind-energy-" + stage + "-investigate.json"), unexpected)
        raise ValueError("unexpected outcome in horizontal-shear energy control")
    if a.locked:
        save(
            r / "locked-wind-energy.ready.json",
            dict(policies=len(names), no_lift_flights=29 * len(names)),
        )


if __name__ == "__main__":
    main()
