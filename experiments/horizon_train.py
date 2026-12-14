"""Matched recurrent PPO budgets and an unannounced weakening-lift curriculum."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
from cockpit_train import digest, study
from day_train import BUDGET, Practice, create
from season import ROOT
from season_train import SEEDS, draw, make_view
from stable_baselines3.common.callbacks import BaseCallback

OUT = ROOT / "experiments/results/horizon"
DOC = ROOT / "docs/horizon"
ARMS = ("short", "long", "fade")
SOURCES = [
    "experiments/horizon_train.py",
    "experiments/season.py",
    "experiments/season_train.py",
    "experiments/day_train.py",
    "models/autonomous_pilot/model.zip",
    "docs/season/training-weather.csv",
    "docs/season/calibration.json",
]


def path(arm, seed):
    return OUT / f"{arm}-{seed}.zip"


def exposure(seed, i):
    # Replace four out of every ten launches. Preserve the regular draw on the others.
    order = np.random.default_rng([seed, i // 10, 401]).permutation(10)
    return ("decay", "decay", "weaker", "weaker")[order[i % 10]] if order[i % 10] < 4 else None


class Training(Practice):
    def __init__(self, seed, arm):
        super().__init__("lstm", seed, "residual", 4 * BUDGET)
        self.recipe = arm
        self.sky_counts = {}

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.count = 0
        i = self.count
        wx, p, _, change, _ = draw(self.root, i)
        if self.recipe == "fade":
            change = exposure(self.root, i) or change
        self.sky_counts[change] = self.sky_counts.get(change, 0) + 1
        self.plane = make_view(p, wx, self.root + i, change, self.strategy, self.arm)
        self.count += 1
        return self.plane.reset(seed=self.root + i)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if self.recipe == "fade":
            # Smooth reserve cost, based only on the panel. No indicator of actual weather.
            h = self.plane.env.frame.panel.altitude
            r -= 0.025 * float(np.clip((550 - h) / 400, 0, 1)) ** 2
        return obs, r, term, trunc, info


class Snap(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_start(self):
        env = self.model.get_env().envs[0].unwrapped
        if self.num_timesteps * env.cadence == BUDGET and env.recipe == "long":
            save(self.model, env, "short")


def save(model, env, arm):
    f = path(arm, env.root)
    assert env.decisions * env.cadence == (BUDGET if arm == "short" else BUDGET * 4)
    model.save(f)
    r = dict(
        arm=arm,
        seed=env.root,
        decisions=env.decisions,
        seconds=env.seconds,
        episodes=env.ends,
        finished=env.finishes,
        starts=env.sky_counts,
        updates=model._n_updates,
        sha256=digest(f),
    )
    f.with_suffix(".json").write_text(json.dumps(r, indent=2) + "\n")
    print(arm, env.root, env.decisions, env.finishes, flush=True)


def train_one(job):
    arm, seed = job
    f = path(arm, seed)
    if not f.with_suffix(".json").exists():
        env = Training(seed, arm)
        model = create(env)
        model.learn(env.budget // env.cadence, callback=Snap())
        save(model, env, arm)


def train(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    lock = {p: digest(ROOT / p) for p in SOURCES}
    file = OUT / "inputs.json"
    if file.exists() and json.loads(file.read_text()) != lock:
        raise ValueError("Training inputs changed")
    file.write_text(json.dumps(lock, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        jobs = [pool.submit(train_one, (a, s)) for s in SEEDS for a in ("long", "fade")]
        for j in as_completed(jobs):
            j.result()
    rows = []
    for a in ARMS:
        for s in SEEDS:
            f = path(a, s)
            row = json.loads(f.with_suffix(".json").read_text())
            assert row["sha256"] == digest(f) and row["seed"] == s and row["arm"] == a
            rows.append(row)
    (DOC / "training.json").write_text(json.dumps(dict(inputs=lock, runs=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    train(parser.parse_args().workers)
