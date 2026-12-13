"""Fly one audited Completion course with the experimental controller, optionally side by side."""

import argparse
import json
from pathlib import Path

import numpy as np
import roll_study as study
from flight_confirm import ARMS, Combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=94150018)
    parser.add_argument("--sky", choices=["shifted", "changing"], default="changing")
    parser.add_argument(
        "--level", default="night:many", help="A task-sampled level, e.g. night:sparse"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Also fly original and tracker alone"
    )
    parser.add_argument("--out", type=Path, default=study.ROOT / "experiments/results/hybrid-demo")
    args = parser.parse_args()
    study.B.one_thread()
    sampler = study.run.level_cfg(args.level).get("task_sampler")
    if sampler is None:
        parser.error("Select a level with a task sampler")
    n = len(sampler(np.random.default_rng(args.seed))["turnpoints"])
    family = args.level.split(":")[-1]
    folder = args.out / args.sky / args.level.replace(":", "-") / str(args.seed)
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for arm in ARMS if args.compare else ("hybrid",):
        job = (family, args.seed, n, "completion", arm, folder, True)
        row = study.flight(job, Combined, args.sky, {family: args.level})
        rows.append(row)
        assert row["fingerprint"] == rows[0]["fingerprint"]
        print(
            f"{arm:10} {row['outcome']}   {row['seconds']:.0f} s   minimum {row['min_alt']:.1f} m"
        )
    (folder / ("comparison.json" if args.compare else "hybrid.json")).write_text(
        json.dumps(rows, indent=2)
    )
    print(folder)


if __name__ == "__main__":
    main()
