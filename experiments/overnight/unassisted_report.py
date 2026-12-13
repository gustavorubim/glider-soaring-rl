"""Compare the two locked PPO actors against each reference without final-glide guidance."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.efficiency import shared_efficiency  # noqa: E402
from overnight.lab import digest, measure, paired, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402
from overnight.source_revisions import verified_scorer  # noqa: E402


def representative(reference, candidate):
    ref = {(r["condition"], r["seed"]): r for r in reference}
    new = {(r["condition"], r["seed"]): r for r in candidate}
    shared = [k for k in sorted(ref) if ref[k]["outcome"] == new[k]["outcome"] == "finished"]
    if shared:
        ratios = {k: float(new[k]["seconds"]) / float(ref[k]["seconds"]) for k in shared}
        middle = median(ratios.values())
        return min(
            shared, key=lambda k: abs(ratios[k] - middle)
        ), "nearest the median shared-finish elapsed ratio"
    different = [k for k in sorted(ref) if ref[k]["outcome"] != new[k]["outcome"]]
    if different:
        return different[0], "first differing terminal outcome in condition and seed order"
    return min(ref), "first launch in condition and seed order"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root, out = a.root.resolve(), a.out.resolve()
    while not (root / "locked-guidance.ready.json").exists():
        if not a.wait:
            raise ValueError("locked raw-policy flights are incomplete")
        if (root / "STOP").exists():
            return
        time.sleep(20)
    primary = json.loads((root / "locked.json").read_text())["candidate"]
    speed = json.loads((root / "speed-nomination.json").read_text())["candidate"]
    sealed = cases("general")
    expected = {
        (label, str(seed))
        for label in {x[0] for x in sealed}
        for seed in [x[3] for x in sealed if x[0] == label][:5]
    }
    episode_file = out / "locked-guidance-episodes.csv"
    records = read_rows(episode_file)
    original = json.loads((out / "locked-guidance.json").read_text())
    names = list(dict.fromkeys(("cap", "warm", primary["name"], speed["name"])))
    groups = {n: [x for x in records if x["policy"] == n and x["guidance"] == "off"] for n in names}
    for name, rows in groups.items():
        if {(x["condition"], x["seed"]) for x in rows} != expected or len(rows) != len(expected):
            raise ValueError("wrong standalone flight sample")
        scored = measure(rows)
        if any(scored[k] != v for k, v in original[name]["raw"].items()):
            raise ValueError("standalone scores differ from guidance study")
    registry = json.loads((root / "state.json").read_text())["registry"]
    for c in (primary, speed):
        if digest(c["model"]) != c["sha256"] or registry[c["name"]]["sha256"] != c["sha256"]:
            raise ValueError("standalone report refers to different frozen weights")
    comparisons = {
        n: {
            ref: dict(
                paired=paired(groups[ref], groups[n]),
                efficiency=shared_efficiency(groups[ref], groups[n]),
            )
            for ref in ("cap", "warm")
        }
        for n in dict.fromkeys((primary["name"], speed["name"]))
    }
    key, selection = representative(groups["cap"], groups[primary["name"]])
    scores = root / "films/locked-unassisted"
    scores.mkdir(parents=True, exist_ok=True)
    weights = ("cap", primary["name"])
    for n in weights:
        record = next(v for v in groups[n] if (v["condition"], v["seed"]) == key)
        with (scores / (n + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
            writer.writeheader()
            writer.writerow(record)
    gif = EXP.parent / "docs/media/overnight_general/locked-unassisted.gif"
    subprocess.run(
        [
            sys.executable,
            str(EXP / "overnight/film.py"),
            "--engine",
            str(verified_scorer(root, "general")),
            "--scores",
            str(scores),
            "--registry",
            str(root / "state.json"),
            "--policies",
            *weights,
            "--labels",
            "Capped PPO alone",
            "Locked PPO alone",
            "--modes",
            "off",
            "off",
            "--condition",
            key[0],
            "--seed",
            key[1],
            "--title",
            "Two learned pilots without glide guidance",
            "--out",
            str(gif),
        ],
        check=True,
    )
    save(
        out / "unassisted-comparison.json",
        dict(
            comparisons=comparisons,
            cohort=[dict(policy=n, **measure(rows)) for n, rows in groups.items()],
            input_sha256=digest(episode_file),
            film=dict(condition=key[0], seed=int(key[1]), selection=selection, sha256=digest(gif)),
        ),
    )
    save(
        root / "unassisted-handoff.ready.json",
        dict(flights=sum(map(len, groups.values())), film=gif.name),
    )


if __name__ == "__main__":
    main()
