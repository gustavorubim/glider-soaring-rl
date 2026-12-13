"""Compare both frozen candidates on identical tasks and an identical shared-finish cohort."""

import argparse
import csv
import json
import sys
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.figures import draw  # noqa: E402
from overnight.lab import digest, measure, read_rows, save  # noqa: E402
from overnight.qualify import compare  # noqa: E402
from overnight.witnesses import witnessed  # noqa: E402


def align(groups):
    indexed = {}
    for pilot, rows in groups.items():
        by_key = {(r["panel"], r["condition"], r["seed"]): r for r in rows}
        if len(by_key) != len(rows):
            raise ValueError("duplicate scored launch")
        indexed[pilot] = by_key
    base = indexed["cap"]
    for pilot, by_key in indexed.items():
        if base.keys() != by_key.keys() or any(
            base[k]["fingerprint"] != by_key[k]["fingerprint"] for k in base
        ):
            raise ValueError("unmatched joint comparison: " + pilot)
    return indexed


def common_flights(by_policy):
    keys = [
        k
        for k in by_policy["cap"]
        if all(rows[k]["outcome"] == "finished" for rows in by_policy.values())
    ]
    measures = {}
    for name, rows in by_policy.items():
        selected = [rows[k] for k in keys]
        measures[name] = dict(
            n=len(keys),
            mean_elapsed_min=mean(float(v["seconds"]) / 60 for v in selected) if keys else None,
            mean_circle_min=mean(float(v["circle_s"]) / 60 for v in selected) if keys else None,
            mean_on_course_straight_pct=mean(
                100 * float(v["straight_s"]) / float(v["seconds"]) for v in selected
            )
            if keys
            else None,
            mean_course_speed_kmh=mean(
                3600 * float(v["km"]) / float(v["seconds"]) for v in selected
            )
            if keys
            else None,
        )
    return measures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()
    while not all((root / f).exists() for f in ("handoff.ready.json", "speed-handoff.ready.json")):
        if not a.wait:
            raise ValueError("both locked study reports are required")
        if (root / "STOP").exists():
            return
        time.sleep(20)
    general = json.loads((out / "qualification.json").read_text())
    speed = json.loads((out / "speed-qualification.json").read_text())
    name = general["decision"]["locked_name"]
    fast = speed["name"]
    if speed["primary"] != name:
        raise ValueError("mismatched general nomination")
    labels = {"cap": "Capped reference", "warm": "Warm start", name: "General candidate"}
    if fast != name:
        labels[fast] = "Speed candidate"
    else:
        labels[name] = "General and speed candidate"
    record = defaultdict(list)
    for row in read_rows(out / "sealed-episodes.csv"):
        record[row["policy"]].append(row)
    speedrows = read_rows(out / "speed-alternative-episodes.csv")
    if fast not in record:
        record[fast] = speedrows
    if set(record) != set(labels):
        raise ValueError("missing comparison pilot")
    indexed = align(record)
    all_panels = {}
    primary_pairs = []
    conditions = []
    transfer_slices = []
    for panel in ("core", "general", "stress", "streets", "polar", "soundings"):
        by = {n: {k: r for k, r in indexed[n].items() if k[0] == panel} for n in labels}
        for n, rows in by.items():
            for condition in sorted({k[1] for k in rows}):
                subset = [r for k, r in rows.items() if k[1] == condition]
                conditions.append(
                    dict(panel=panel, condition=condition, pilot=n, **measure(subset))
                )
        data = {n: list(rows.values()) for n, rows in by.items()}
        if panel == "general":
            for n, rows in data.items():
                for axis, edges in (("start_alt", (850.0, 1050.0)), ("km", (75.0, 125.0))):
                    bins = [[], [], []]
                    for row in rows:
                        value = float(row[axis])
                        bins[bisect_right(edges, value)].append(row)
                    for label, part in zip(
                        (f"<{edges[0]:g}", f"{edges[0]:g}–<{edges[1]:g}", f"≥{edges[1]:g}"),
                        bins,
                        strict=True,
                    ):
                        if part:
                            transfer_slices.append(
                                dict(pilot=n, variable=axis, interval=label, **measure(part))
                            )
        all_panels[panel] = dict(
            starts={n: measure(v) for n, v in data.items()}, common=common_flights(by)
        )
        all_panels[panel]["witnessed"] = witnessed(data)
        if panel in ("core", "general"):
            for n in dict.fromkeys((name, fast)):
                for ref in ("cap", "warm"):
                    pair = compare(data[ref], data[n])
                    primary_pairs.append(
                        dict(
                            panel=panel,
                            policy=n,
                            reference=ref,
                            completion_sign_p=pair["paired_sign_p"],
                            elapsed_ratio=pair["elapsed_ratio"],
                            shared_finishes=pair["common"],
                            faster=pair["shared_flight_efficiency"]["faster"],
                            tied=pair["shared_flight_efficiency"]["tied"],
                            median_elapsed_ratio=pair["shared_flight_efficiency"][
                                "median_elapsed_ratio"
                            ],
                            elapsed_ci95=pair["flight_bootstrap_ci95"]["shared_elapsed_ratio"],
                            circling_delta_min=pair["circle_minutes_delta"],
                            circling_ci95=pair["flight_bootstrap_ci95"][
                                "shared_circling_delta_min"
                            ],
                        )
                    )
            draw(
                data,
                list(labels.values()),
                panel.capitalize() + " task completions",
                EXP.parent / "docs/media/overnight_general" / ("joint-" + panel + ".png"),
            )
    public = dict(
        pilots=labels,
        main_recommendation=general["decision"]["tag"],
        speed_recommendation=speed["decision"],
        panels=all_panels,
        primary_paired_comparisons=primary_pairs,
    )
    save(out / "joint-comparison.json", public)
    with (out / "joint-conditions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(conditions[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(conditions)
    with (out / "shifted-launch-and-distance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(transfer_slices[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(transfer_slices)
    lines = [
        "# Which pilot to promote?",
        "",
        f"The general candidate is `{name}` ({public['main_recommendation']}). The speed nomination is `{fast}` ({public['speed_recommendation']}).",
        "",
        "### Outcomes on every start",
        "",
        "| Panel | Pilot | Finished | Landouts | Timeouts | Finishes always ≥300 m | Low seconds per launch | Deadline cost | Reserve-qualified deadline cost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, values in all_panels.items():
        for n, v in values["starts"].items():
            lines.append(
                f"| {panel} | {labels[n]} | {v['finished']}/{v['n']} | {v['landouts']} | {v['timeouts']} | {v['safe']} | {v['low_s']:.1f} | {v['cost']:.3f} | {v['reserve_deadline_cost']:.3f} |"
            )
    lines += [
        "",
        "Deadline cost is the elapsed fraction on a completed course and one on any failure. The reserve-qualified version also charges one for any finish that crossed below 300 m. Lower values are better.",
        "",
        "### Elapsed time and circling on exactly the same finishes",
        "",
        "Each row within a panel uses only the tasks that every listed pilot completed. The table above retains each launch, including failures.",
        "",
        "| Panel | Pilot | Common finishes | Elapsed min | Circling min | On-course straight flight, % | Course speed, km/h |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for panel, values in all_panels.items():
        for n, v in values["common"].items():
            metrics = [
                v[k]
                for k in (
                    "mean_elapsed_min",
                    "mean_circle_min",
                    "mean_on_course_straight_pct",
                    "mean_course_speed_kmh",
                )
            ]
            lines.append(
                f"| {panel} | {labels[n]} | {v['n']} | "
                + " | ".join("—" if x is None else f"{x:.1f}" for x in metrics)
                + " |"
            )
    lines += [
        "",
        "[Paired general comparison](scorecard.md) · [Paired speed comparison](speed-scorecard.md) · [Every condition](joint-conditions.csv) · [Run commands](training.csv)",
    ]
    lines.extend(
        [
            "",
            "### Which missed courses another pilot completed?",
            "",
            "A witness is an actual completed run on the identical course and weather. The count across pilots describes overlap, and cannot be achieved by choosing a pilot after seeing the outcome.",
            "",
            "| Panel | Courses | At least one finish | At least one finish always above reserve | General pilot missed with a witness | Speed pilot missed with a witness |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for panel, values in all_panels.items():
        coverage = values["witnessed"]
        lines.append(
            f"| {panel} | {coverage['starts']} | {coverage['one_or_more_finished']} | {coverage['one_or_more_safe_finishes']} | {coverage['per_policy'][name]['missed_with_a_witness']} | {coverage['per_policy'][fast]['missed_with_a_witness']} |"
        )
    (out / "decision.md").write_text("\n".join(lines) + "\n")
    with (out / "decision.md").open("a") as f:
        f.write(
            "\n### Paired completion and speed uncertainty\n\nThe completion p-value uses discordant outcomes. The elapsed interval is a paired bootstrap on shared finishes. A completion p-value alone provides no time interval. The conservative two-nomination completion threshold is 0.025.\n\n"
        )
        f.write(
            "| Panel | Candidate | Reference | Completion p | Faster / shared finishes | Mean elapsed ratio (95% interval) |\n|---|---|---|---:|---:|---:|\n"
        )
        for v in primary_pairs:
            ci = v["elapsed_ci95"]
            timing = "—" if ci is None else f"{v['elapsed_ratio']:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"
            f.write(
                f"| {v['panel']} | {labels[v['policy']]} | {labels[v['reference']]} | {v['completion_sign_p']:.3g} | {v['faster']} / {v['shared_finishes']} | {timing} |\n"
            )
        f.write(
            "\n[Locked-pilot flight behaviour](locked-flight-behaviour.md) · [Shifted flights by launch altitude and task distance](shifted-launch-and-distance.csv)\n"
        )
    if (out / "reproduce-selected.md").exists():
        with (out / "decision.md").open("a") as f:
            f.write(
                "\n[Selected policy training stages, commits and original commands](reproduce-selected.md)\n"
            )
    save(
        root / "joint-handoff.ready.json",
        dict(primary=name, speed=fast, comparison_sha256=digest(out / "joint-comparison.json")),
    )


if __name__ == "__main__":
    main()
