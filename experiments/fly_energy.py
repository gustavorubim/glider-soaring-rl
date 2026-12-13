"""Fly an opt-in route planner or compare all five controls on one matched task."""

import argparse
import json
from pathlib import Path

import numpy as np
import roll_study as study
from energy_control import ARMS, Planner
from flight_confirm import Combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="night:many")
    parser.add_argument("--sky", choices=["changing", "shifted"], default="changing")
    parser.add_argument("--seed", type=int, default=94150018)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--arm", choices=ARMS, default="route")
    group.add_argument("--compare", action="store_true")
    parser.add_argument("--out", type=Path, default=study.ROOT / "experiments/results/energy-demo")
    args = parser.parse_args()
    study.B.one_thread()
    sampler = study.run.level_cfg(args.level).get("task_sampler")
    if sampler is None:
        parser.error("This command requires a sampled task.")
    n = len(sampler(np.random.default_rng(args.seed))["turnpoints"])
    family = args.level.split(":")[-1]
    folder = args.out / args.sky / args.level.replace(":", "-") / str(args.seed)
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for arm in ARMS if args.compare else (args.arm,):
        job = (family, args.seed, n, "completion", arm, folder, False)
        r = study.flight(
            job, Combined if arm == "hybrid" else Planner, args.sky, {family: args.level}
        )
        rows.append(r)
        assert r["fingerprint"] == rows[0]["fingerprint"]
        print(f"{arm:10} {r['outcome']:12} {r['seconds']:6.0f} s   lowest {r['min_alt']:5.0f} m")
    (folder / ("comparison.json" if args.compare else f"{args.arm}.json")).write_text(
        json.dumps(rows, indent=2)
    )
    print(folder)


if __name__ == "__main__":
    main()
