"""Score the corrected Core and visual challengers on the same tasks."""

import argparse
import time

import pandas as pd
import torch
import world_sense as W
import world_thermal as T
from world_les import library
from world_sense_study import PANELS
from world_visual_weather import FILE

from soaring_rl.world import fleet

OUT = T.OUT.parent / "visual"
FIRST = dict(val=T.FIRST["val"], demo=972000000, visual=973000000)
SEEDS = T.SEEDS
ARMS = ("core", "camera", "predict", "direct", "control")


def pilot(arm, seed):
    if arm in ("core", "camera"):
        return T.pilot(arm, seed)
    from world_visual_sensor import Visual

    if arm == "predict":
        from world_visual_predict import load

        return Visual(W.load(T.parent(seed))[0], arm, load(seed)), T.settings()
    return Visual(W.load(OUT / f"{arm}-{seed}.pt")[0], arm), T.settings()


def evaluate(arm, seed, panel, split, volumes):
    path = OUT / split / f"{panel}--{arm}-{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST[split], FIRST[split] + T.COUNT)
    if path.exists():
        rows = pd.read_csv(path)
    else:
        start = time.monotonic()
        actor, kw = pilot(arm, seed)
        if panel == "les":
            kw["volumes"] = volumes
        rows = W.fly(actor, seeds, split=split, n=1536, **kw, **PANELS[panel])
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
    p.add_argument("arms", nargs="+", choices=ARMS)
    p.add_argument("--panels", nargs="+", choices=T.MAIN + T.EXTRA, default=T.MAIN)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if not 0 <= args.worker < args.workers:
        p.error("invalid worker index")
    torch.set_num_threads(1)
    if args.confirm:
        from world_visual_report import verify

        finalist = verify()
        if not set(args.arms) <= {
            "core",
            finalist,
            "camera",
            *({"control"} if finalist == "direct" else set()),
        }:
            raise ValueError("Unfrozen comparison")
        fleet.Book._cache = fleet.Book(FILE)
        fleet._STARTS.clear()
    jobs = [(a, s, k) for a in args.arms for k in args.panels for s in SEEDS]
    volumes = None
    for a, s, k in jobs[args.worker :: args.workers]:
        if k == "les" and volumes is None:
            volumes = library("val")
        evaluate(a, s, k, "visual" if args.confirm else "val", volumes)


if __name__ == "__main__":
    main()
