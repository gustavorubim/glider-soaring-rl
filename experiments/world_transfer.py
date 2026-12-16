"""Paired 2 x 2 PPO continuation study. Run from the repository root."""

import argparse
import hashlib
import json
from pathlib import Path

import world_train
from world_les import library

from soaring_rl.world import fleet, lift
from soaring_rl.world.policy import load

ROOT = fleet.ROOT
FROZEN = ROOT / "docs/world/frozen.json"
ARMS = ("control", "wide", "guided", "both")
SEEDS = (4, 1, 2, 3, 5)
STUDY = ROOT / "experiments/results/world/transfer"
STEPS = 2_097_152


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sources():
    old = json.loads(FROZEN.read_text())
    files = old["pilots"] | {"upper": old["upper"]}
    for name, entry in files.items():
        if digest(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Wrong starting checkpoint for {name}")
    if digest(lift.MODEL) != old["lift"]:
        raise ValueError("Lift model changed")
    return {k: v["path"] for k, v in files.items()}


def checkpoint(arm, seed):
    if arm == "base":
        return Path(json.loads(FROZEN.read_text())["pilots"][f"world-{seed}"]["path"])
    return world_train.OUT / f"transfer-{arm}-{seed + 20}-last.pt"


def recipe(arm, seed, files):
    flags = [
        "--name", f"transfer-{arm}", "--seed", str(seed + 20), "--fixed-budget",
        "--start", files[f"world-{seed}"], "--decisions", str(STEPS), "--les", "0.15",
        "--lr", "0.0001", "--entropy", "0.002", "--batch", "8192", "--report", "2",
    ]
    if arm in ("wide", "both"):
        flags += ["--mix", "0,0.5,1,0.5"]
    if arm in ("guided", "both"):
        flags += ["--teacher", files["upper"], "--guide", "0.08", "--guide-until", "0.6"]
    return world_train.options().parse_args(flags)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a = p.parse_args()
    files = sources()
    volumes = library("train")
    for seed in a.seeds:
        for arm in a.arms:
            run = recipe(arm, seed, files)
            path = checkpoint(arm, seed)
            if path.exists():
                _, meta = load(path)
                same = all(meta.get(k) == v for k, v in json.loads(json.dumps(vars(run))).items())
                if not same or meta["at"] != STEPS:
                    raise ValueError(f"Different recipe in {path}")
                print("already complete", path.name, flush=True)
                continue
            print("starting", path.name, flush=True)
            world_train.train(run, volumes=volumes)
            print("finished", path.name, digest(path), flush=True)


if __name__ == "__main__":
    main()
