"""Paired reliability study. Use 1,536 concurrent aircraft to match the archived controls."""

import argparse
import json
import time

import pandas as pd
import torch
import world_sense as W
import world_thermal as T
import world_visual as V
from world_routes_camera import Optics
from world_routes_weather import FILE
from world_sense_study import PANELS
from world_transfer import digest

from soaring_rl.world import fleet

OUT = T.OUT.parent / "routes"
FIRST = dict(val=V.FIRST["val"], demo=982000000, routes=983000000)
SEEDS = T.SEEDS
MAIN = ("normal", "rough16", "mixed", "mixed16")
VALIDATION = (*MAIN, "sparse", "stale", "false")
CONFIRM = (*MAIN, "false", "stress")
WEATHER = dict(mixed="normal", mixed16="rough16", false="normal", sparse="normal", stale="normal")
SCENE = dict(normal="clean", rough16="clean", mixed16="mixed", stress="mixed")
OLD = json.loads((T.DOCS.parent / "visual/freeze.json").read_text())


def predictor(seed):
    path = V.OUT / f"predict-{seed}.pt"
    key = path.relative_to(fleet.ROOT).as_posix()
    if digest(path) != OLD["files"][key]:
        raise ValueError("Predictive weights changed")
    return path


def pilot(arm, seed, panel, n):
    if arm == "core":
        return T.pilot(arm, seed)
    scene = SCENE.get(panel, panel)
    if arm == "predict":
        predictor(seed)
        actor, kw = V.pilot(arm, seed)
        actor.camera = Optics(n, scene)
        return actor, kw
    if arm != "rank":
        raise ValueError(arm)
    from world_routes_policy import Ranked, load

    return Ranked(W.load(T.parent(seed))[0], load(OUT / f"rank-{seed}.pt"), scene), T.settings()


def jobs(split):
    panels = VALIDATION if split == "val" else CONFIRM
    for arm in ("core", "predict", "rank"):
        for panel in panels:
            if arm == "core" and panel in WEATHER:
                continue
            if split == "val" and arm != "rank" and panel in T.MAIN:
                continue
            for seed in SEEDS:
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
        kw.update(PANELS[WEATHER.get(panel, panel)])
        rows = W.fly(actor, seeds, split=split, n=1536, **kw)
    if rows.seed.tolist() != list(seeds) or not rows.outcome.between(1, 4).all():
        raise ValueError(path)
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        tmp.replace(path)
        print(
            path.stem, round(100 * rows.outcome.eq(1).mean(), 2), round(time.monotonic() - start, 1)
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=("core", "predict", "rank"))
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if not 0 <= args.worker < args.workers:
        p.error("invalid worker")
    torch.set_num_threads(1)
    split = "routes" if args.confirm else "val"
    if args.confirm:
        from world_routes_report import verify

        verify()
        fleet.Book._cache = fleet.Book(FILE)
        fleet._STARTS.clear()
    todo = [j for j in jobs(split) if j[0] in args.arms]
    for arm, panel, seed in todo[args.worker :: args.workers]:
        evaluate(split, arm, panel, seed)


if __name__ == "__main__":
    main()
