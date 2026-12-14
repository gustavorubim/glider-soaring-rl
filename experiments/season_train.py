"""Frozen development days, 60/30/10 exposure by launch and independent training seeds."""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from cockpit_train import digest, study
from day_train import BUDGET, METHODS, FlightView, Practice, train
from season import CHALLENGES, EXTREMES, MIX, OUT, REPORT, ROOT, Sky, context, table
from season_weather import calendar, extract

SEEDS = (381000000, 382000000, 383000000)
RECIPES = {a: ("residual", a) for a in METHODS}
RECIPES.update(direct_ppo=("cockpit", "ppo"), direct_sac=("cockpit", "sac"))


def prepare():
    sys.path.insert(0, str(ROOT / "experiments/results/flight-archive/deps"))
    from numcodecs import blosc

    blosc.set_nthreads(1)
    data = []
    for pair in calendar():
        if pair[0].startswith("2023"):
            rows, info = extract(pair)
            if not rows:
                print(info["day"], info["status"][:80])
            data.extend(rows)
    frame = pd.DataFrame(data)
    frame.to_csv(REPORT / "training-weather.csv", index=False)
    print("available", len(frame) // 7, "launches", len(training()))
    print([p.km for _, p in training()])


@lru_cache(1)
def training():
    items = [(wx, p) for wx, p, s in table("training-weather.csv").values() if s == "train" and p]
    if len(items) < 20 or any(not p.day.startswith("2023") for _, p in items):
        raise ValueError("Insufficient or contaminated training calendar")
    return items


def draw(root, i):
    rng = np.random.default_rng([root, i // 10, 951])
    tier = rng.permutation(MIX)[i % 10]
    rng = np.random.default_rng([root, i, 952])
    wx, p = training()[rng.integers(len(training()))]
    change = {
        "primary": "normal",
        "challenge": rng.choice(CHALLENGES),
        "stress": rng.choice(EXTREMES),
    }[tier]
    return wx, p, str(tier), str(change), rng.random()


def make_view(p, wx, seed, change, strategy, arm, drill=False):
    env = Sky(p, wx, seed, change)
    if drill:
        task = env.task_sampler
        env.task_sampler = lambda rng: dict(task(rng), recovery_launch=True)
    view = FlightView(env, strategy, arm, context(p, wx))
    view.env.outages = change == "outage"
    return view


class SeasonalPractice(Practice):
    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.count = 0
        wx, p, tier, change, r = draw(self.root, self.count)
        drill = self.arm in ("recovery", "both") and r < max(0, 0.8 - self.seconds / self.budget)
        self.drills += int(drill)
        j = self.root + self.count
        self.plane = make_view(p, wx, j, change, self.strategy, self.arm, drill)
        self.count += 1
        obs, _ = self.plane.reset(seed=j)
        return obs, {}


def checkpoint(name, s):
    return OUT / name / f"{RECIPES[name][1]}-{s}.zip"


def run(job):
    name, s = job
    strategy, arm = RECIPES[name]
    path = checkpoint(name, s)
    meta = path.with_suffix(".json")
    if meta.exists():
        record = json.loads(meta.read_text())
        if digest(path) != record["sha256"] or not record["updates"]:
            raise ValueError(path)
    else:
        record = train(
            (arm, s), strategy=strategy, budget=BUDGET, folder=path.parent, factory=SeasonalPractice
        )
    launched = [draw(s, i)[2] for i in range(record["episodes"] + 1)]
    return dict(recipe=name, tiers={k: launched.count(k) for k in set(MIX)}, **record)


def lock():
    return {
        str(p.relative_to(ROOT).as_posix()): digest(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("season.py"),
            Path(__file__).with_name("day_train.py"),
            ROOT / "models/autonomous_pilot/model.zip",
            ROOT / "models/cockpit_pilot/model.zip",
            REPORT / "calibration.json",
            REPORT / "training-weather.csv",
        ]
    }


def fit(workers):
    training()
    OUT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "training-lock.json"
    if path.exists() and json.loads(path.read_text()) != lock():
        raise ValueError("Training inputs changed")
    path.write_text(json.dumps(lock(), indent=2) + "\n")
    t = time.monotonic()
    results = []
    for name in RECIPES:
        (OUT / name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        jobs = [
            pool.submit(run, (name, s))
            for s in SEEDS
            for name in (
                "direct_sac",
                "direct_ppo",
                "lstm",
                "balanced",
                "sac",
                "ppo",
                "td3",
                "both",
                "recovery",
                "manager",
            )
        ]
        for job in as_completed(jobs):
            r = job.result()
            print(r["recipe"], r["train_seed"], r["episodes"], r["finishes"], r["wall"], flush=True)
            results.append(r)
    (REPORT / "training.json").write_text(
        json.dumps(
            dict(
                wall=round(time.monotonic() - t, 2),
                runs=sorted(results, key=lambda r: (r["recipe"], r["train_seed"])),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--workers", type=int, default=18)
    a = parser.parse_args()
    prepare() if a.action == "prepare" else fit(a.workers)
