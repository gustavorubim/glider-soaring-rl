"""Paired flights, observational decision counts and counterfactual field approaches."""

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from numba import njit
from world_frontier_map import OUT, estimator, filename
from world_frontier_train import ARMS, PARENTS, STEPS, decisions, target
from world_frontier_weather import ARCHIVE, DOCS
from world_tools import Network, fly
from world_transfer import ROOT, SEEDS, digest

from soaring_rl.world import air, fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load

FIRST = {"val": 980_000_000, "frontier": 990_000_000}
COUNT = 4096
STANDARD = {"normal": {}, "stress": {"shift": 1.0}}
DRIFT = {
    "drift": dict(shift=1.0, drift_sd=12.0),
    "reference": dict(shift=1.0, drift_sd=12.0, calibrate_sd=8.0),
}
FACTORS = {key: dict(factor=key) for key in ("width", "strength", "drag", "instruments", "latency")}
DIAGNOSTICS = {
    **FACTORS,
    "unguarded": dict(shift=1.0, guard=0.0),
    **DRIFT,
    "poor-reference": dict(shift=1.0, drift_sd=12.0, calibrate_sd=25.0),
}
SETTINGS = {**STANDARD, **DIAGNOSTICS}
LOCK = DOCS / "freeze.json"
STATS = (
    "weak",
    "weak_stay",
    "useful",
    "useful_leave",
    "approach",
    "closest_approach",
    "closest_proxy",
)


@njit(cache=True)
def closest(s, p):
    x, y = s[f.S_GX], s[f.S_GY]
    ci, cj = math.floor(x / 2500), math.floor(y / 2500)
    nearest, tx, ty = 30000.0, 0.0, 0.0
    for i in range(ci - 3, ci + 4):
        for j in range(cj - 3, cj + 4):
            key = air.key(p[f.P_FIELD_SEED], i, j, 5)
            if air.unit(key, 0) > p[f.P_FIELD_PROB]:
                continue
            a, b = (i + air.unit(key, 1)) * 2500, (j + air.unit(key, 2)) * 2500
            d = math.hypot(a - x, b - y)
            if d < nearest:
                nearest, tx, ty = d, a, b
    return nearest, tx, ty


@njit(cache=True)
def approach(state, p, sky, vol, meta, climbs, weather, stream, tx, ty):
    """Launch a copy of the dynamics after scoring. Do not move the scored aircraft."""
    s = state.copy()
    memory = climbs.copy()
    rng = np.empty(1, np.uint64)
    rng[0] = stream
    s[f.S_MODE] = f.LAND
    cmd, act = np.zeros(2), np.zeros(5)
    for t in range(181):
        f.refresh(s, p, sky, weather)
        if s[f.S_H] - s[f.S_GND] <= 50.0:
            return 0
        if math.hypot(tx - s[f.S_X], ty - s[f.S_Y]) <= 250.0:
            return 1
        if t < 180:
            course = math.atan2(tx - s[f.S_GX], ty - s[f.S_GY])
            f.autopilot(s, p, act, course, cmd)
            f.second(s, p, sky, vol, meta, memory, rng, 0, cmd)
    return 0


class Logged(Network):
    """The actor sees only observations. Follow-up approaches run after termination."""

    def __init__(self, actor):
        super().__init__(actor)
        self.counts = None
        self.events = []

    def __call__(self, obs, flt):
        action, plan = super().__call__(obs, flt)
        if self.counts is None:
            self.counts = np.zeros((flt.n, 4), np.int64)
        weak, useful = decisions(obs)
        self.counts[:, 0] += weak
        self.counts[:, 1] += weak & ((action == f.LEFT) | (action == f.RIGHT))
        self.counts[:, 2] += useful
        self.counts[:, 3] += useful & (action == f.CRUISE)
        return action, plan

    def watch(self, b):
        for i in np.flatnonzero(b.ended):
            s, p = b.st[i], b.pr[i]
            ranked = near = proxy = 0
            if s[f.S_OUTCOME] in (f.FIELD, f.CRASHED):
                best = np.zeros((3, 4))
                f.fields(s, p, best)
                d, x, y = closest(s, p)
                proxy = int(d < 10 * (s[f.S_H] - s[f.S_GND] - 50.0))
                args = (s, p, b.sky[i], b.vol, b.meta, b.climbs[i], b.book.W, b.rng[i])
                if d < 30000.0:
                    ranked = approach(*args, s[f.S_GX] + best[0, 0], s[f.S_GY] + best[0, 1])
                    near = ranked if abs(d - best[0, 2]) < 1e-6 else approach(*args, x, y)
            self.events.append((b.names[i]["seed"], *self.counts[i], ranked, near, proxy))
            self.counts[i] = 0


def manifest():
    files = sorted((ROOT / "soaring_rl/world").glob("*.py"))
    files += [
        ROOT / "experiments" / ("world_" + key + ".py")
        for key in (
            "frontier_flights",
            "frontier_map",
            "frontier_train",
            "frontier_weather",
            "tools",
            "train",
            "lift",
            "les",
            "transfer",
        )
    ]
    files += [PARENTS, lift.MODEL, DOCS / "design.md"]
    return dict(
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        count=COUNT,
        first=FIRST,
        settings=SETTINGS,
        every=24,
        seconds=10,
    )


def expected(split, winner=None):
    arms = ("wide", *ARMS) if split == "val" else tuple(dict.fromkeys(("wide", "extra", winner)))
    for s in SEEDS:
        for arm in arms:
            for panel in STANDARD:
                yield panel, arm, s
        for panel in DIAGNOSTICS if split == "val" else DRIFT:
            yield panel, "wide", s


def identity(config, split, panel, arm, s):
    return dict(
        config,
        split=split,
        panel=panel,
        arm=arm,
        seed=s,
        weights=digest(target(arm, s)),
        map_sha=digest(filename(s)) if arm in ("prob", "both") else None,
    )


def read(path, expected):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta != dict(expected, csv=digest(path)):
        raise ValueError(f"Stale result {path}")
    d = pd.read_csv(path)
    start = FIRST[expected["split"]]
    if (
        d.seed.tolist() != list(range(start, start + COUNT))
        or not d.outcome.isin((1, 2, 3, 4)).all()
        or d.isna().any().any()
        or (d.seconds <= 0).any()
    ):
        raise ValueError(f"Bad results {path}")
    return d


def configuration(split):
    cfg = manifest()
    if split == "val":
        return dict(cfg, weather=digest(fleet.WEATHER))
    lock = json.loads(LOCK.read_text())
    if any(lock[k] != v for k, v in cfg.items()) or digest(ARCHIVE) != lock["weather"]:
        raise ValueError("Frozen sources or holdout changed")
    for key, sha in lock["finalists"].items():
        arm, s = key.split("-")
        if digest(target(arm, int(s))) != sha:
            raise ValueError(f"Changed {key}")
    for s in SEEDS:
        if digest(filename(s)) != lock["maps"][str(s)]:
            raise ValueError(f"Changed map {s}")
    return dict(cfg, weather=lock["weather"])


def freeze():
    val = DOCS / "val.json"
    choice = json.loads(val.read_text())
    winner = choice["winner"]
    finalists = {f"{a}-{s}": digest(target(a, s)) for _, a, s in expected("frontier", winner)}
    for name, sha in finalists.items():
        if sha != choice["receipts"]["normal/" + name]["weights"]:
            raise ValueError("Weights changed since selection")
    lock = dict(
        manifest(),
        winner=winner,
        eligible=choice["eligible"],
        weather=digest(ARCHIVE),
        finalists=finalists,
        maps={str(s): digest(filename(s)) for s in SEEDS},
        val=digest(val),
        report=digest(ROOT / "experiments/world_frontier_report.py"),
    )
    with LOCK.open("x") as fp:
        json.dump(lock, fp, indent=2)


@torch.no_grad()
def score(split, panel, arm, s, cfg, old):
    folder = OUT / split / panel
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{arm}-{s}.csv"
    meta = path.with_suffix(".json")
    info = identity(cfg, split, panel, arm, s)
    if path.exists() and meta.exists():
        read(path, info)
        return
    guard = path.with_suffix(".lock")
    guard.touch(exist_ok=False)
    try:
        actor, run = load(target(arm, s))
        if run["seconds"] != 10 or run["every"] != 24 or (arm != "wide" and run["at"] != STEPS):
            raise ValueError(run)
        if info["map_sha"]:
            if run["map_sha"] != info["map_sha"]:
                raise ValueError("Map does not match training")
            est = estimator(filename(s))
        elif arm == "blind":
            est = None
        else:
            est = old
        pilot = Logged(actor)
        d = fly(
            pilot,
            range(FIRST[split], FIRST[split] + COUNT),
            n=1536,
            split=split,
            estimator=est,
            watch=pilot.watch,
            every=24,
            seconds=10,
            **SETTINGS[panel],
        )
        events = pd.DataFrame(pilot.events, columns=["seed", *STATS])
        d = d.merge(events, on="seed", validate="one_to_one")
        if len(d) != COUNT:
            raise ValueError("Missing flights")
        tmp = path.with_suffix(".tmp")
        d.to_csv(tmp, index=False)
        tmp.replace(path)
        meta.write_text(json.dumps(dict(info, csv=digest(path)), indent=2))
        read(path, info)
        print(split, panel, arm, s, round(100 * (d.outcome == 1).mean(), 2), flush=True)
    finally:
        guard.unlink(missing_ok=True)


def main(a):
    torch.set_num_threads(1)
    if a.stage == "freeze":
        return freeze()
    split = a.stage
    cfg = configuration(split)
    winner = None
    if split == "frontier":
        winner = json.loads(LOCK.read_text())["winner"]
        fleet.Book._cache = fleet.Book(ARCHIVE)
        fleet._STARTS.clear()
    old = lift.load()
    jobs = list(expected(split, winner))
    if a.group == "diag":
        jobs = [j for j in jobs if j[0] not in STANDARD]
    elif a.group == "policies":
        jobs = [j for j in jobs if j[0] in STANDARD]
    for i, (panel, arm, s) in enumerate(jobs):
        if s not in a.seeds or i % a.workers != a.worker:
            continue
        until = time.monotonic() + 1800
        if a.wait:
            while not target(arm, s).exists() or target(arm, s).stat().st_size < 2_000_000:
                if time.monotonic() > until:
                    raise TimeoutError(target(arm, s))
                time.sleep(5)
        score(split, panel, arm, s, cfg, old)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["val", "freeze", "frontier"])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--group", choices=["all", "policies", "diag"], default="all")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.worker < args.workers:
        p.error("Worker must be in [0, workers)")
    main(args)
