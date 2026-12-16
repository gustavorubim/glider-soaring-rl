"""Paired evaluation of the frozen world pilots and their PPO continuations.

Run the validation arms first. Freeze the finalists and configuration before
running confirm. New data and raw scores stay local.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from world_holdout import ARCHIVE
from world_tools import Classic, Network, fly, summary
from world_transfer import ARMS, FROZEN, ROOT, SEEDS, STUDY, checkpoint, digest, sources

from soaring_rl.world import fleet, lift
from soaring_rl.world.policy import load

COUNT = 4096
FIRST = {"val": 950_000_000, "confirm": 960_000_000}
PANELS = {"normal": 0.0, "stress": 1.0}
DOCS = ROOT / "docs/world/robustness"
LOCK = DOCS / "freeze.json"
SENSOR = {
    "low40": {"alt_bias": -40.0},
    "zero": {"alt_bias": 0.0},
    "high40": {"alt_bias": 40.0},
    "high40-margin": {"alt_bias": 40.0, "guard": 1550.0},
    "margin": {"guard": 1550.0},
    "ground": {"calibrate_sd": 8.0},
    "unguarded": {"guard": 0.0},
}


def read_rows(path, split):
    d = pd.read_csv(path)
    if d.seed.tolist() != list(range(FIRST[split], FIRST[split] + COUNT)):
        raise ValueError(f"Incomplete or duplicated panel in {path}")
    if not d.outcome.isin([1, 2, 3, 4]).all() or d.isna().any().any():
        raise ValueError(f"Invalid results in {path}")
    return d


def manifest():
    """Tie the panel, observation cadence, and source versions to the weather book."""
    files = sorted((ROOT / "soaring_rl/world").glob("*.py"))
    files += [ROOT / "experiments" / f"world_{s}.py" for s in
              ("train", "transfer", "tools", "holdout", "robustness")]
    files += [FROZEN, lift.MODEL, ROOT / "docs/world/classic.json", ROOT / "models/world/pilot.pt"]
    return {
        "first": FIRST, "count": COUNT, "panels": PANELS, "seconds": 10, "every": 24,
        "files": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    }


def arm_file(arm, seed):
    if arm == "upper":
        return Path(json.loads(FROZEN.read_text())["upper"]["path"])
    return checkpoint(arm, seed)


def freeze(winner, sensor):
    sources()
    if digest(ROOT / "models/world/pilot.pt") != digest(checkpoint("base", 4)):
        raise ValueError("Packaged checkpoint does not match the selected seed")
    entrants = {"base", winner, "upper"}
    rows = {f"{arm}-{s}": digest(arm_file(arm, s)) for arm in sorted(entrants)
            for s in (SEEDS if arm != "upper" else (1,))}
    result = dict(manifest(), finalists=rows, winner=winner, sensor=sensor, weather=digest(ARCHIVE))
    DOCS.mkdir(exist_ok=True, parents=True)
    with LOCK.open("x") as out:
        json.dump(result, out, indent=2)


def evaluate(split, panel, name, arm, seed, net, env, sensor=None):
    folder = STUDY / split / panel
    folder.mkdir(parents=True, exist_ok=True)
    csv = folder / f"{name}.csv"
    meta = csv.with_suffix(".json")
    settings = SENSOR[sensor] if sensor else {}
    weights = digest(arm_file(arm, seed)) if arm != "classic" else None
    identity = dict(env, arm=arm, seed=seed, weights=weights, settings=settings, split=split, panel=panel)
    if csv.exists() and meta.exists():
        saved = json.loads(meta.read_text())
        if saved != dict(identity, csv=digest(csv)):
            raise ValueError(f"Stale result {csv}")
        read_rows(csv, split)
        return
    guard = csv.with_suffix(".lock")
    guard.touch(exist_ok=False)
    try:
        if csv.exists() and meta.exists():
            raise FileExistsError(f"Another worker finished {csv}, retry")
        with torch.no_grad():
            if arm == "classic":
                params = json.loads((ROOT / "docs/world/classic.json").read_text())["without_map"]["params"]
                pilot, est = Classic(params, False), None
            else:
                actor, run = load(arm_file(arm, seed))
                if (run["map"], run["seconds"], run["every"]) != (
                    "true" if arm == "upper" else "learned", env["seconds"], env["every"]
                ):
                    raise ValueError("Observation settings differ from training")
                pilot, est = Network(actor), lift.Perfect() if arm == "upper" else net
            results = fly(pilot, range(FIRST[split], FIRST[split] + COUNT), n=1536, split=split,
                          estimator=est, shift=PANELS[panel], every=env["every"], seconds=env["seconds"], **settings)
            tmp = csv.with_suffix(".tmp")
            results.to_csv(tmp, index=False)
            d = read_rows(tmp, split)
            tmp.replace(csv)
            meta.write_text(json.dumps(dict(identity, csv=digest(csv)), indent=2))
            print(split, panel, name, summary(d).round(2).to_dict(), "overrides",
                  round(100 * (d.overrides > 0).mean(), 2), flush=True)
    finally:
        guard.unlink(missing_ok=True)


def run(stage, seeds, arms, wait=False):
    torch.set_num_threads(1)
    sources()
    split = "confirm" if stage == "confirm" else "val"
    files = manifest()
    if split == "confirm":
        frozen = json.loads(LOCK.read_text())
        if any(frozen[k] != v for k, v in files.items()) or digest(ARCHIVE) != frozen["weather"]:
            raise ValueError("Frozen sources, settings or archive changed")
        for key, sha in frozen["finalists"].items():
            arm, s = key.split("-")
            if digest(arm_file(arm, int(s))) != sha:
                raise ValueError(f"Changed finalist {key}")
        fleet.Book._cache = fleet.Book(ARCHIVE)
        fleet._STARTS.clear()
        files["weather"] = frozen["weather"]
    else:
        files["weather"] = digest(fleet.WEATHER)
    est = lift.load()

    def score(arm, s=4, sensor=None):
        name = f"{arm}-{s}" + (f"-{sensor}" if sensor else "")
        for panel in PANELS:
            evaluate(split, panel, name, arm, s, est, files, sensor)

    if stage == "sensors":
        score("base")
        for sensor in SENSOR:
            score("base", sensor=sensor)
    elif stage == "validate":
        for s in seeds:
            for arm in arms:
                if wait:
                    path = arm_file(arm, s)
                    deadline = time.monotonic() + 600
                    while not path.exists() or path.stat().st_size < 1_000_000:
                        if time.monotonic() > deadline:
                            raise TimeoutError(path)
                        time.sleep(5)
                score(arm, s)
    else:
        for s in SEEDS:
            for arm in ("base", frozen["winner"]):
                score(arm, s)
                if s == 4 and frozen["sensor"]:
                    score(arm, s, frozen["sensor"])
        score("classic")
        score("upper", 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("sensors", "validate", "freeze", "confirm"))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=("base", *ARMS), default=("base", *ARMS))
    p.add_argument("--winner", choices=ARMS)
    p.add_argument("--sensor", choices=("ground", "margin"))
    p.add_argument("--wait", action="store_true", help="Wait for pending validation checkpoints")
    a = p.parse_args()
    if a.stage == "freeze":
        if not a.winner:
            p.error("Specify --winner to freeze")
        freeze(a.winner, a.sensor)
    else:
        run(a.stage, a.seeds, a.arms, a.wait)
