"""Reconstruct the absolute duration and length of each low-altitude spell in audited replays."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from clearance_exposure import low_intervals
from film import record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    eng = a.engine.resolve()
    r = a.root.resolve()
    sys.path[:0] = [str(eng / "experiments"), str(eng)]
    import run

    from overnight.audit import AuditedFlight

    c = json.loads((r / "state.json").read_text())["registry"][a.policy]
    torch.set_num_threads(1)
    with a.scores.open() as f:
        rows = list(csv.DictReader(f))
    traces = []
    for row in rows:
        if row["outcome"] != "finished" or not float(row["low_s"]):
            continue
        label = row["condition"]
        level, sky = label.split("@") if "@" in label else ("test:" + label, "reference")
        track, _, res = record(run, AuditedFlight, c, level, sky, int(row["seed"]), row)
        spells = low_intervals(track[:, 0], track[:, 3])
        durations = [b - a for a, b in spells]
        if sum(durations) != float(row["low_s"]):
            raise ValueError("low spells disagree with audited duration")
        traces.append(
            dict(
                policy=a.policy,
                condition=label,
                seed=row["seed"],
                min_alt_m=res["min_alt"],
                low_s=res["low_s"],
                longest_low_s=max(durations),
                spells=spells,
            )
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(traces, indent=2) + "\n")


if __name__ == "__main__":
    main()
