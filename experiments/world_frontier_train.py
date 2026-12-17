"""Continue all five frozen wide pilots at an equal budget, keeping the actor cockpit-only."""

import argparse
import json
import time

import world_train
from world_frontier_map import MIX, estimator, filename
from world_les import library
from world_transfer import ROOT, SEEDS, checkpoint, digest

from soaring_rl.world import cockpit, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load

ARMS = ("extra", "blind", "prob", "thermal", "both")
PARENTS = ROOT / "docs/world/robustness/freeze.json"
STEPS = 2_621_440
IDX = {name: i for i, name in enumerate(cockpit.NAMES)}


def parent(seed):
    frozen = json.loads(PARENTS.read_text())
    p = ROOT / "models/world/wide.pt" if seed == 4 else checkpoint("wide", seed)
    if (
        digest(p) != frozen["finalists"][f"wide-{seed}"]
        or digest(lift.MODEL) != frozen["files"]["models/world/lift.pt"]
    ):
        raise ValueError("Changed starting weights")
    return p


def target(arm, seed):
    return (
        parent(seed) if arm == "wide" else world_train.OUT / f"frontier-{arm}-{seed + 31}-last.pt"
    )


def decisions(obs):
    turning = (obs[:, IDX["is_left"]] + obs[:, IDX["is_right"]]) > 0.5
    established = turning & (obs[:, IDX["mode_time"]] >= 0.2)
    agl = obs[:, IDX["agl"]]
    rate = obs[:, IDX["te30"]] * 3
    weak = established & (agl > 0.6) & (rate < 0.25)
    useful = established & (agl < 0.6) & (rate > 0.6) & (obs[:, IDX["margin0"]] < 0)
    return weak, useful


def thermal_cost(obs, action):
    """Discourage persisting in weak lift high up and abandoning useful lift low."""
    weak, useful = decisions(obs)
    keep = (action == f.LEFT) | (action == f.RIGHT)
    return -0.025 * (weak & keep) - 0.12 * (useful & (action == f.CRUISE))


def recipe(arm, seed):
    args = [
        "--name",
        "frontier-" + arm,
        "--seed",
        str(seed + 31),
        "--start",
        str(parent(seed)),
        "--fixed-budget",
        "--decisions",
        str(STEPS),
        "--envs",
        "2048",
        "--horizon",
        "64",
        "--batch",
        "8192",
        "--lr",
        "0.00008",
        "--entropy",
        "0.002",
        "--report",
        "4",
        "--mix",
        ",".join(map(str, MIX)),
        "--les",
        "0.15",
    ]
    if arm == "blind":
        args += ["--map", "none", "--drop", "map"]
    run = world_train.options().parse_args(args)
    run.thermal_cost = arm in ("thermal", "both")
    if arm in ("prob", "both"):
        run.map = "probability"
        run.map_sha = digest(filename(seed))
    return run


def train(seeds, arms):
    volumes = library("train")
    for seed in seeds:
        for arm in arms:
            if arm in ("prob", "both"):
                deadline = time.monotonic() + 1800
                while not filename(seed).exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError(filename(seed))
                    time.sleep(5)
            run = recipe(arm, seed)
            dest = target(arm, seed)
            if dest.exists():
                _, meta = load(dest)
                if meta["at"] != STEPS or any(
                    meta.get(k) != v for k, v in json.loads(json.dumps(vars(run))).items()
                ):
                    raise ValueError(f"Stale {dest}")
                continue
            print("Starting", seed, arm, flush=True)
            factory = (lambda s=seed: estimator(filename(s))) if run.map == "probability" else None
            world_train.train(
                run,
                volumes=volumes,
                estimator_factory=factory,
                reward_adjustment=thermal_cost if run.thermal_cost else None,
            )
            print("finished", arm, seed, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a = p.parse_args()
    train(a.seeds, a.arms)
