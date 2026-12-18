"""Run paired full-flight reliability comparisons on validation or the sealed calendar."""

import argparse
import json
import time

import pandas as pd
import torch
import world_routes as R
import world_sense as W
import world_thermal as T
import world_visual_predict as P
from world_sense_study import PANELS
from world_trust_policy import ARMS, Pilot
from world_trust_weather import FILE

from soaring_rl.world import fleet

OUT = R.OUT.parent / "trust"
FIRST = dict(val=R.FIRST["val"], demo=992000000, trust=993000000)
ALL = ("core", "predict", *ARMS)


def pilot(arm, seed, panel, n):
    if arm not in ARMS:
        return R.pilot(arm, seed, panel, n)
    R.predictor(seed)
    params = torch.load(OUT / f"trust-{seed}.pt", map_location="cpu", weights_only=True)
    if params["seed"] != seed:
        raise ValueError("Mismatched parent")
    return Pilot(
        W.load(T.parent(seed))[0], P.load(seed), params, arm, R.SCENE.get(panel, panel)
    ), T.settings()


def jobs(split, nominee=None):
    if split == "trust" and nominee not in ARMS:
        raise ValueError("Need frozen candidate")
    for arm in ALL if split == "trust" else ARMS:
        panels = R.CONFIRM if split == "trust" and arm in ("core", "predict", nominee) else R.MAIN
        for panel in panels:
            if arm == "core" and panel in R.WEATHER:
                continue
            for seed in R.SEEDS:
                yield arm, panel, seed


def evaluate(split, arm, panel, seed):
    path = OUT / split / f"{panel}--{arm}-{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST[split], FIRST[split] + T.COUNT)
    if path.exists():
        rows = pd.read_csv(path)
    else:
        start = time.monotonic()
        actor, kw = pilot(arm, seed, panel, 1536)
        rows = W.fly(actor, seeds, split=split, n=1536, **kw, **PANELS[R.WEATHER.get(panel, panel)])
    if rows.seed.tolist() != list(seeds) or not rows.outcome.between(1, 4).all():
        raise ValueError(path)
    if not path.exists():
        if arm in ARMS:
            counters = dict(
                proposals=actor.proposals,
                changed=actor.changed,
                different=actor.different,
                matches=actor.cal.matches if actor.cal else 0,
            )
            path.with_suffix(".json").write_text(json.dumps(counters))
        tmp = path.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        tmp.replace(path)
        print(
            path.stem, round(100 * rows.outcome.eq(1).mean(), 2), round(time.monotonic() - start, 1)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.worker < args.workers:
        p.error("Invalid worker")
    torch.set_num_threads(1)
    split = "trust" if args.confirm else "val"
    winner = None
    if args.confirm:
        from world_trust_report import verify

        winner = verify()
        fleet.Book._cache = fleet.Book(FILE)
        fleet._STARTS.clear()
    for job in list(jobs(split, winner))[args.worker :: args.workers]:
        evaluate(split, *job)
