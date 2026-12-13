"""Measure cylinder overlaps and distance conventions independently of either policy."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP.parent))
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS  # noqa: E402
from soaring_rl.envs.task_generator import build_task  # noqa: E402


def geometry(task):
    points = task.waypoints
    legs = [math.hypot(a.x - b.x, a.y - b.y) for a, b in zip(points, points[1:])]
    slack = [length - a.radius - b.radius for length, a, b in zip(legs, points, points[1:])]
    overlaps = []
    for i, a in enumerate(points):
        for j, b in enumerate(points[i + 1 :], i + 1):
            if i == 0 and j == len(points) - 1:
                continue  # return finish intentionally shares start
            if math.hypot(a.x - b.x, a.y - b.y) < a.radius + b.radius:
                overlaps.append((i, j))
    return dict(
        km=sum(legs) / 1000,
        shortest_leg_m=min(legs),
        min_adjacent_gap_m=min(slack),
        overlapping_pairs=len(overlaps),
        overlapping_adjacent=sum(d < 0 for d in slack),
        edge_distance_lower_bound_m=sum(max(0, d) for d in slack),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-family", type=int, default=3000)
    p.add_argument("--seed-base", type=int, default=73000000)
    a = p.parse_args()
    rows = []
    for i, name in enumerate(
        (
            "ordinary",
            "sparse",
            "wind",
            "long",
            "many",
            "combined",
            "easy",
            "balanced",
            "difficult",
            "departure",
            "recovery",
        )
    ):
        data = []
        for seed in range(a.seed_base + 10000 * i, a.seed_base + 10000 * i + a.per_family):
            task = build_task(NIGHT_LEVELS[name](np.random.default_rng(seed))["turnpoints"])
            g = geometry(task)
            if abs(g["km"] * 1000 - task.total_distance) > 1e-6:
                raise ValueError("distance mismatch")
            data.append(g)
        rows.append(
            dict(
                family=name,
                seed_base=a.seed_base + 10000 * i,
                n=len(data),
                any_overlap=sum(d["overlapping_pairs"] > 0 for d in data),
                adjacent_overlap=sum(d["overlapping_adjacent"] > 0 for d in data),
                min_leg_m=min(x["shortest_leg_m"] for x in data),
                median_lower_bound_ratio=np.median(
                    [x["edge_distance_lower_bound_m"] / (1000 * x["km"]) for x in data]
                ),
            )
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
