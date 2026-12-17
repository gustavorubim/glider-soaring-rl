"""Paired Core comparisons. Each call flies one or more complete 4096-start panels."""

import argparse
import json
import time

import pandas as pd
import torch
import world_sense as W
from world_les import library
from world_sense_centre import Mapped
from world_sense_study import PANELS
from world_thermal_weather import DOCS, FILE
from world_transfer import digest

from soaring_rl.world import fleet, lift

OUT = fleet.ROOT / "experiments/results/world/thermal"
SENSE = OUT.parent / "sensing"
CORE = fleet.ROOT / "models/world"
LOCK = json.loads((DOCS.parent / "sensing/freeze.json").read_text())
SEEDS = (4, 1, 2, 3, 5)
FIRST = {"val": 961000000, "demo": 962000000, "thermal": 963000000}
COUNT = 4096
MAIN = ("normal", "rough16")
EXTRA = ("stress", "les")


def parent(seed):
    path = CORE / "core.pt" if seed == 4 else SENSE / f"pilots/learned-{seed}.pt"
    if digest(path) != LOCK["pilots"][f"learned-{seed}"]:
        raise ValueError("Core checkpoint mismatch")
    return path


def settings(device="cuda"):
    return dict(
        centre=Mapped(CORE / "core-finder.pt", device, hold=0.5),
        centring=dict(miss=1.0),
        every=24,
        estimator=lift.load(CORE / "lift.pt", device),
    )


def pilot(arm, seed):
    p = W.load(parent(seed))[0]
    kw = settings()
    if arm == "core":
        return W.Flyer(p), kw
    if arm == "geometry":
        from world_thermal_geometry import Adaptive

        return Adaptive(p, seed), kw
    if arm == "exit":
        from world_thermal_forks import Departure

        return Departure(p, seed), kw
    if arm in ("extra", "student"):
        from world_thermal_student import trained

        return trained(arm, seed), kw
    from world_thermal_route import route

    return route(p, arm, seed, kw)


def evaluate(arm, seed, panel, split, volumes):
    key = f"{panel}--{arm}-{seed}"
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".csv")
    if path.exists():
        if len(pd.read_csv(path)) != COUNT:
            raise ValueError(path)
        return
    t = time.monotonic()
    flyer, kw = pilot(arm, seed)
    kw.update(PANELS[panel])
    if panel == "les":
        kw["volumes"] = volumes
    first = FIRST[split]
    d = W.fly(flyer, range(first, first + COUNT), split=split, n=1536, **kw)
    if d.seed.tolist() != list(range(first, first + COUNT)) or not d.outcome.between(1, 4).all():
        raise ValueError(key)
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    tmp.replace(path)
    print(key, round(100 * (d.outcome == 1).mean(), 2), round(time.monotonic() - t, 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--panels", nargs="+", choices=MAIN + EXTRA, default=MAIN)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.confirm:
        from world_thermal_report import verify

        finalist = verify()
        if not set(args.arms) <= {"core", finalist, "extra"}:
            raise ValueError("Unfrozen contender")
        fleet.Book._cache = fleet.Book(FILE)
        fleet._STARTS.clear()
    jobs = [(a, s, k) for a in args.arms for k in args.panels for s in SEEDS]
    volumes = None
    for a, s, k in jobs[args.worker :: args.workers]:
        if k == "les" and volumes is None:
            volumes = library("val")
        evaluate(a, s, k, "thermal" if args.confirm else "val", volumes)


if __name__ == "__main__":
    main()
