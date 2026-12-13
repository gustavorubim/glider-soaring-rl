"""Summarize the paired speed study, with stratified uncertainty on common finishes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from speed_study import paired, summary

from soaring_rl.envs.task_generator import CORE_BUCKETS, STRESS_BUCKETS


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def paired_bootstrap(pairs):
    groups = defaultdict(list)
    for a, b in pairs:
        if a["outcome"] == b["outcome"] == "finished":
            groups[a["bucket"]].append(100 * (1 - float(b["seconds"]) / float(a["seconds"])))
    if not groups:
        return None
    gen = np.random.default_rng(81811)
    total = np.zeros(10000)
    for sample in groups.values():
        total += gen.choice(sample, size=(len(total), len(sample)), replace=True).sum(axis=1)
    return np.percentile(total / sum(map(len, groups.values())), [2.5, 97.5]).tolist()


def detail(ref, rows):
    result = summary(ref, rows)
    pairs = paired(ref, rows)
    common = [(a, b) for a, b in pairs if a["outcome"] == b["outcome"] == "finished"]
    result["paired_time_ci95"] = paired_bootstrap(pairs)
    result["finish_above_agl_m"] = {
        str(h): sum(r["outcome"] == "finished" and float(r["min_agl"]) >= h for r in rows)
        for h in (300, 400, 500)
    }
    result["more_low_seconds_flights"] = sum(
        float(b["low_s"]) > float(a["low_s"]) for a, b in pairs
    )
    result["fewer_low_seconds_flights"] = sum(
        float(b["low_s"]) < float(a["low_s"]) for a, b in pairs
    )
    result["low_seconds"] = sum(float(r["low_s"]) for r in rows)
    result["low_seconds_per_launch"] = result["low_seconds"] / len(rows)
    result["reserve_breaches_added"] = sum(
        float(a["low_s"]) == 0 and float(b["low_s"]) > 0 for a, b in pairs
    )
    result["reserve_breaches_avoided"] = sum(
        float(a["low_s"]) > 0 and float(b["low_s"]) == 0 for a, b in pairs
    )
    if common:
        seconds = [float(a["seconds"]) - float(b["seconds"]) for a, b in common]
        result["faster_slower_equal"] = [
            sum(x > 0 for x in seconds),
            sum(x < 0 for x in seconds),
            sum(x == 0 for x in seconds),
        ]
        result["median_minutes_saved"] = median(seconds) / 60
        for label, idx in [("baseline", 0), ("candidate", 1)]:
            flights = [p[idx] for p in common]
            result[label + "_minutes"] = mean(float(r["seconds"]) / 60 for r in flights)
            result[label + "_speed_kmh"] = mean(
                3600 * float(r["task_km"]) / float(r["seconds"]) for r in flights
            )
            result[label + "_circle_minutes"] = mean(float(r["circle_s"]) / 60 for r in flights)
            result[label + "_straight_pct"] = 100 * mean(
                float(r["straight_s"]) / float(r["seconds"]) for r in flights
            )
            result[label + "_climb_per_km"] = mean(
                float(r["climbed_m"]) / float(r["task_km"]) for r in flights
            )
            result[label + "_path_per_course_km"] = mean(
                float(r["path_km"]) / float(r["task_km"]) for r in flights
            )
            result[label + "_median_arrival_agl"] = median(float(r["arrival_agl"]) for r in flights)
            result[label + "_median_minimum_agl"] = median(float(r["min_agl"]) for r in flights)
    return result


def plot(common, dest, policy_label):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), constrained_layout=True)
    for ax, key, label, scale in zip(
        axes,
        ("seconds", "circle_s", "min_agl"),
        ("Task time (hours)", "Time circling (minutes)", "Minimum altitude (m AGL)"),
        (3600, 60, 1),
    ):
        x = np.array([float(a[key]) / scale for a, b in common])
        y = np.array([float(b[key]) / scale for a, b in common])
        limit = max(max(x), max(y)) * 1.06
        ax.plot([0, limit], [0, limit], color="#8b8f96", ls="--", lw=1)
        if key == "min_agl":
            ax.axhline(300, color="#ab711a", ls=":", lw=1)
            ax.axvline(300, color="#ab711a", ls=":", lw=1)
        ax.scatter(x, y, s=20, alpha=0.65, c="#116e79", edgecolors="none")
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Incumbent",
            ylabel=policy_label,
            aspect="equal",
        )
        ax.set_title(label, loc="left", fontweight="bold", fontsize=12)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"{len(common)} core tasks both pilots finished", fontsize=16)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def plot_conditions(final, route, dest):
    fig, ax = plt.subplots(figsize=(8.5, 5.8), constrained_layout=True)
    for i, (lab, rows, color, marker) in enumerate(
        (("Final glide", final, "#176b77", "o"), ("Whole-route glide", route, "#b65d30", "D"))
    ):
        vals = [rows[b]["time_saved_pct"] for b in CORE_BUCKETS]
        loc = np.arange(len(vals)) + (i - 0.5) * 0.22
        ax.scatter(vals, loc, c=color, marker=marker, s=34, label=lab, zorder=3)
    labels = [f"{b}  ({final[b]['common']}/{route[b]['common']})" for b in CORE_BUCKETS]
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#697379", lw=1)
    ax.grid(axis="x", alpha=0.20)
    ax.set_xlabel("Mean elapsed time saved on common finishes (%)")
    ax.set_title("Time savings by core condition", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["right", "top", "left"]].set_visible(False)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="study results directory")
    p.add_argument("--figure", type=Path, help="optional paired scatter plot")
    args = p.parse_args()
    selection = json.loads((args.out / "selection.json").read_text())
    reference = defaultdict(list)
    for r in read(args.out / "test.csv"):
        reference[r["policy"]].append(r)
    if (args.out / "route_test.csv").exists():
        reference["route"] = read(args.out / "route_test.csv")
    base = reference["incumbent"]
    results = {}
    for name, rows in reference.items():
        results[name] = {}
        for label, buckets in [("core", CORE_BUCKETS), ("stress", STRESS_BUCKETS)]:
            subset = [r for r in rows if r["bucket"] in buckets]
            if subset:
                results[name][label] = detail(base, subset)
    winner = selection["winner"]
    results["by_bucket"] = {
        b: detail(base, [r for r in reference[winner] if r["bucket"] == b])
        for b in (*CORE_BUCKETS, *STRESS_BUCKETS)
    }
    if "route" in reference:
        for label, buckets in (("core", CORE_BUCKETS), ("stress", STRESS_BUCKETS)):
            subset = [r for r in reference["route"] if r["bucket"] in buckets]
            results.setdefault("route_vs_final", {})[label] = detail(reference["final"], subset)
        results["route_by_bucket"] = {
            b: detail(base, [r for r in reference["route"] if r["bucket"] == b])
            for b in (*CORE_BUCKETS, *STRESS_BUCKETS)
        }
    results["cruise_vs_final"] = detail(reference["final"], reference["cruise"])
    small_ids = {(r["bucket"], r["seed"]) for r in reference["cruise"]}
    small_base = [r for r in base if (r["bucket"], r["seed"]) in small_ids]
    results["small_panel_baseline"] = detail(small_base, small_base)
    pure = selection["pure_ppo"]
    control = selection["matched_control"]
    control_ids = {(r["bucket"], r["seed"]) for r in reference[control]}
    matched_pure = [r for r in reference[pure] if (r["bucket"], r["seed"]) in control_ids]
    results["pure_vs_control"] = detail(reference[control], matched_pure)
    validation = read(args.out / "validation.csv")
    val_base = [r for r in validation if r["policy"] == "incumbent"]
    if (args.out / "route_validation.csv").exists():
        validation += read(args.out / "route_validation.csv")
    results["validation_details"] = {
        name: detail(val_base, [r for r in validation if r["policy"] == name])
        for name in sorted({r["policy"] for r in validation})
    }
    if (args.out / "fresh.csv").exists():
        fresh = read(args.out / "fresh.csv")
        results["fresh"] = {}
        for sim in sorted({r["simulator"] for r in fresh}):
            subset = [r for r in fresh if r["simulator"] == sim]
            ref = [r for r in subset if r["policy"] == "incumbent"]
            results["fresh"][sim] = {
                n: detail(ref, [r for r in subset if r["policy"] == n])
                for n in sorted({r["policy"] for r in subset})
            }
    if (args.out / "reserve500.csv").exists():
        sample = read(args.out / "reserve500.csv")
        ref = [r for r in sample if r["policy"] == "incumbent"]
        results["reserve500"] = {
            name: detail(ref, [r for r in sample if r["policy"] == name])
            for name in ("incumbent", "route")
        }
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        plot_name = "route" if "route" in reference else winner
        plot_rows = [r for r in reference[plot_name] if r["bucket"] in CORE_BUCKETS]
        both = [
            (a, b) for a, b in paired(base, plot_rows) if a["outcome"] == b["outcome"] == "finished"
        ]
        if both:
            plot(
                both,
                args.figure,
                "Whole-route guidance" if plot_name == "route" else "Final-glide guidance",
            )
        if "route_by_bucket" in results:
            plot_conditions(
                results["by_bucket"],
                results["route_by_bucket"],
                args.figure.with_name("by-condition.png"),
            )
    (args.out / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
