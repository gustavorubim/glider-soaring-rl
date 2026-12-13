"""Summarize observed and simulated tracks while preserving the cohort and detector sensitivities."""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = {
    "cap": "Capped pilot",
    "control.s711.k375000": "Speed candidate",
    "windtrial_sonde_log_mix.s7601.k125000": "Wind-trained candidate",
}
METRICS = (
    "circling_pct",
    "rising_circle_pct",
    "revolution_s",
    "rising_circle_mps",
    "straight_pct",
    "straight_ground_kmh",
    "airborne_min",
)
HUMAN = "Nitra club-class logs"
MATCHED = "Nitra 1 Hz logs"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def quartiles(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
    return dict(
        n=len(vals), q25_median_q75=np.percentile(vals, [25, 50, 75]).tolist() if vals else None
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    src = r / "empirical-comparison"
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    required = [
        "sources.json",
        "cadence.csv",
        "quality.csv",
        "club-flights.csv",
        *(n + ".csv" for n in POLICIES),
    ]
    while not all((src / n).exists() and (src / n).stat().st_size for n in required):
        if not a.wait:
            raise RuntimeError("missing behavioural replay")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    cohort = {HUMAN: read(src / "club-flights.csv")}
    cohort[MATCHED] = [
        x for x in cohort[HUMAN] if float(x["fraction_native_seconds_at_one_hz"]) >= 0.90
    ]
    for n, label in POLICIES.items():
        all_rows = read(src / (n + ".csv"))
        if len(all_rows) != 240:
            raise ValueError("incomplete simulated ranking replay")
        cohort[label] = [x for x in all_rows if x["status"] == "accepted"]
    stats = {}
    primary = {}
    for threshold in (2.0, 3.0, 4.0):
        subset = {
            group: [v for v in rows if float(v["turn_deg_s"]) == threshold]
            for group, rows in cohort.items()
        }
        if threshold == 3:
            primary = subset
        stats[str(threshold)] = {
            key: {metric: quartiles(rows, metric) for metric in METRICS}
            for key, rows in subset.items()
        }

    def flight_key(x):
        return x["condition"], x["seed"]

    common = set.intersection(*[{flight_key(x) for x in primary[k]} for k in POLICIES.values()])
    matched = {
        name: {
            metric: quartiles([x for x in primary[name] if flight_key(x) in common], metric)
            for metric in METRICS
        }
        for name in POLICIES.values()
    }
    fast_logging = [x for x in primary[HUMAN] if float(x["median_fix_s"]) <= 5]
    day_tables = {
        day: {
            metric: quartiles([r for r in primary[HUMAN] if r["day"] == day], metric)
            for metric in METRICS
        }
        for day in sorted(set(r["day"] for r in primary[HUMAN]))
    }
    sensitivity = read(src / "cadence.csv")
    coarse = [x for x in sensitivity if x["status"] == "accepted"]
    source = json.loads((src / "sources.json").read_text())
    result = dict(
        primary_threshold_deg_s=3,
        by_threshold=stats,
        sim_matched_keys=len(common),
        paired_simulation=matched,
        field_by_day=day_tables,
        dense_native_field={k: quartiles(fast_logging, k) for k in METRICS},
        thinned_dense_field=dict(
            attempted=len(sensitivity),
            qualified=len(coarse),
            delta={
                key: quartiles(coarse, key + "_delta")
                for key in ("circling_pct", "revolution_s", "straight_ground_kmh")
            },
        ),
        sources=source,
        field_quality=read(src / "quality.csv"),
    )
    (out / "flight-behaviour.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(src / "club-flights.csv", out / "club-track-measures.csv")
    shutil.copyfile(src / "cadence.csv", out / "club-cadence-check.csv")
    sim = []
    for n in POLICIES:
        sim.extend(read(src / (n + ".csv")))
    with (out / "sim-track-measures.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in sim for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sim)
    labels = [MATCHED, *POLICIES.values()]
    colors = ["#394851", "#337a82", "#7064a1", "#b66b32"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained", sharey=True)
    for ax, (key, title) in zip(
        axes,
        [
            ("circling_pct", "Time circling (%)"),
            ("revolution_s", "One revolution (s)"),
            ("straight_ground_kmh", "Straight ground speed (km/h)"),
        ],
        strict=True,
    ):
        for i, label in enumerate(labels):
            values = stats["3.0"][label][key]["q25_median_q75"]
            if values:
                lo, med, hi = values
                ax.hlines(i, lo, hi, color=colors[i], linewidth=4)
                ax.scatter(
                    med, i, color=colors[i], s=50, zorder=3, edgecolors="white", linewidths=0.8
                )
        ax.set_xlabel(title)
        ax.set_ylim(3.5, -0.5)
        ax.grid(axis="x", alpha=0.17)
        ax.margins(x=0.16)
    axes[0].set_yticks(range(len(labels)), [f"{label} ({len(primary[label])})" for label in labels])
    fig.suptitle(
        "Circling and cruise at one-second recording cadence · median and middle 50%",
        fontsize=13,
    )
    a.image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.image, dpi=145)
    plt.close(fig)
    columns = [
        ("circling_pct", "Circling, %"),
        ("revolution_s", "Revolution, s"),
        ("rising_circle_mps", "Rising circles, m/s"),
        ("straight_ground_kmh", "Straight ground speed, km/h"),
    ]
    text = [
        "# Recorded and simulated flight behaviour",
        "",
        "The same GPS-track estimator was applied to the club-class recorder files and replays of the ranking pilots. The table gives medians of per-flight values. The primary field cohort logged at one-second intervals for at least 90% of valid in-window recording time, matching the native one-second simulation. The full, mixed-cadence field population appears separately. Simulated landouts and finishes both enter when the track qualifies.",
        "",
        "| Cohort | Eligible / recorded | " + " | ".join(t for _, t in columns) + " |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in [MATCHED, *POLICIES.values(), HUMAN]:
        record = stats["3.0"][label]
        values = [
            f"{record[k]['q25_median_q75'][1]:.1f}" if record[k]["n"] else "—" for k, _ in columns
        ]
        total = (
            sum(q["flight_files"] for q in source["archives"]) if label in (HUMAN, MATCHED) else 80
        )
        text.append(f"| {label} | {len(primary[label])}/{total} | " + " | ".join(values) + " |")
    text += [
        "",
        f"Recorder cadence materially changes the estimate. Thinning denser field records to approximately eight-second fixes changed median circling share by {result['thinned_dense_field']['delta']['circling_pct']['q25_median_q75'][1]:.1f} percentage points in the {len(coarse)} logs accepted both ways. Field and simulation cohorts still differ in aircraft, terrain and weather.",
        "",
        "![Recorded and simulated flight behaviour](../media/overnight_general/flight-behaviour.png)",
        "",
        "The organizer published six club-class day archives for the 2012 Pribina Cup in Nitra, Slovakia. The April 7 files all fell below the duration or horizontal-span criterion. The remaining qualifying logs span five days. Pilots can recur across days. Airframes, terrain, weather, launches and courses differ from the simulated ASK-21. These data describe a racing cohort. They provide no real-aircraft safety or task-completion rate for either policy. [Organizer archive](https://www.pribinacup.sk/2012/igc-files/) · [FAI recorder format](https://www.fai.org/sites/default/files/igc_specification_2024_with_al9_0.pdf)",
        "",
        "Each track must include at least one hour of movement, span 15 km and cover at least 90% of its analysis window. The first ten and last five minutes are excluded. Valid segments are resampled every five seconds. Circling requires at least 270° of continuous same-direction ground-track change at 3°/s or more. Rising circles average at least 0.2 m/s. Straight segments change track at most 2°/s for at least 20 seconds. Recorded climb rates use pressure altitude where available, otherwise GNSS altitude. Simulated replay positions and geometric altitudes have no added logger noise. Ground speed includes wind. Bank angles and terrain elevations are absent from the recorder comparison.",
        "",
        f"The JSON includes 2°/s and 4°/s detector variants, day-level summaries, a native-cadence sensitivity, and a simulation-only subset of {len(common)} identical tasks meeting the track filters for all three pilots. The duration and span filters were motivated by a larger study of soaring trajectories. Its phase detector differs from this one. [Study of recorded soaring flights](https://pmc.ncbi.nlm.nih.gov/articles/PMC13641945/) · [Numerical results, source URLs and archive hashes](flight-behaviour.json)",
        "",
        "## Independent cross-country speed context",
        "",
        f"The French federation meteorology commission published an anonymized NetCoupe extract of {source['netcoupe']['total']:,} flights for further analysis. The following rows use the {source['netcoupe']['france']:,} records with French launch-country metadata, divided by optimized cross-country distance. The published speed uses that optimized distance and the whole recorded duration. The simulator scores declared waypoint courses. Weather, terrain and aircraft also differ. [FFVP commission data release and definitions](https://www.volavoile.net/topic/14587-analyse-des-vols-d%C3%A9pos%C3%A9s-sur-la-netcoupe-entre-2004-et-2022/)",
        "",
        "| Optimized distance, km | Flights | Recorded cross-country speed, km/h (25th / median / 75th) |",
        "|---|---:|---:|",
    ]
    for v in source["netcoupe"]["bands"]:
        q = " / ".join(f"{x:.1f}" for x in v["q25_median_q75_kmh"])
        text.append(f"| {v['lower_km']}–<{v['upper_km']} | {v['flights']:,} | {q} |")
    if (out / "recorder-cadence.md").exists():
        text.extend(
            ["", "[Matched one-second and eight-second recorder checks](recorder-cadence.md)"]
        )
    (out / "flight-behaviour.md").write_text("\n".join(text) + "\n")
    (r / "empirical-comparison.ready.json").write_text(
        json.dumps(dict(eligible={k: len(v) for k, v in primary.items()}, common=len(common)))
        + "\n"
    )


if __name__ == "__main__":
    main()
