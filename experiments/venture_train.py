"""Learn strategic options on a frozen tactical pilot and retain budget checkpoints."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from cockpit_train import digest, study
from day_train import BUDGET, FlightView, create
from day_world import parent
from horizon_train import Training
from season_train import ROOT, SEEDS, Sky, context, draw
from stable_baselines3.common.callbacks import BaseCallback

DOC = ROOT / "docs/venture"
OUT = ROOT / "experiments/results/venture"
ARMS = ("recurrent", "strategic")
STEPS = (BUDGET // 2, BUDGET, 2 * BUDGET, 4 * BUDGET)


def intent(frame, choice):
    """Route offset, lift preference and speed bias, from visible instruments only."""
    nav = frame.nav
    offset = float(choice[0]) * 0.32 * min(1.0, nav.distance / 2500)
    if not nav.started:
        offset = 0.0
    scale = 1 + 0.65 * float(choice[1])
    return replace(
        frame,
        nav=replace(nav, bearing=nav.bearing + offset),
        clouds=tuple(scale * c for c in frame.clouds),
    )


class StrategicView(FlightView):
    """The manager chooses a 32 s intent. The tactical PPO controls the glider every second."""

    def __init__(self, env, case=None):
        super().__init__(env, "residual", "manager", case)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, **kwargs):
        self.choice = np.zeros(3, np.float32)
        return super().reset(**kwargs)

    def observation(self, obs):
        # Carry the previous intent across decision boundaries for the manager's last motor output.
        if self.ctx is None:
            return super().observation(obs)
        self.cmd = self.motor.read(intent(self.env.frame, self.choice))
        return np.concatenate((obs, self.cmd, self.ctx)).astype(np.float32)

    def step(self, action):
        if self.env.frame.panel.tick % self.cadence == 0:
            self.choice = action.copy()
        cmd = self.cmd.copy()
        cmd[1] = np.clip(cmd[1] + 0.20 * self.choice[2] * (1 - abs(cmd[0])), -1, 1)
        obs, r, term, trunc, info = self.env.step(cmd)
        return self.observation(obs), r, term, trunc, info


class StrategyTraining(Training):
    def __init__(self, seed):
        super().__init__(seed, "long")
        self.cadence = 32
        self.arm = "manager"
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.count = 0
        wx, p, _, change, _ = draw(self.root, self.count)
        j = self.root + self.count
        self.sky_counts[change] = self.sky_counts.get(change, 0) + 1
        self.plane = StrategicView(Sky(p, wx, j, change), context(p, wx))
        self.plane.env.outages = change == "outage"
        self.count += 1
        return self.plane.reset(seed=j)


def checkpoint(arm, seed, budget):
    return OUT / f"{arm}-{seed}-{budget}.zip"


def save(model, env):
    budget = env.decisions * env.cadence
    arm = "strategic" if isinstance(env, StrategyTraining) else "recurrent"
    f = checkpoint(arm, env.root, budget)
    model.save(f)
    result = dict(
        name=arm,
        train_seed=env.root,
        budget=budget,
        seconds=env.seconds,
        updates=model._n_updates,
        episodes=env.ends,
        finishes=env.finishes,
        starts=env.sky_counts,
        sha256=digest(f),
    )
    f.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(arm, env.root, budget, env.ends, env.finishes, flush=True)


class Snap(BaseCallback):
    def _on_step(self):
        return True

    def _on_rollout_start(self):
        env = self.model.get_env().envs[0].unwrapped
        if self.num_timesteps * env.cadence in STEPS:
            save(self.model, env)


def train_one(job):
    arm, seed = job
    parent.cache_clear()
    if not checkpoint(arm, seed, STEPS[-1]).with_suffix(".json").exists():
        env = Training(seed, "long") if arm == "recurrent" else StrategyTraining(seed)
        model = create(env)
        model.learn(STEPS[-1] // env.cadence, callback=Snap())
        save(model, env)
    result = []
    for b in STEPS:
        p = checkpoint(arm, seed, b)
        row = json.loads(p.with_suffix(".json").read_text())
        assert row["sha256"] == digest(p) and row["budget"] == b
        result.append(row)
    return result


def train(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(__file__),
        *(
            ROOT / "experiments" / f
            for f in ("horizon_train.py", "day_train.py", "season_train.py", "season.py")
        ),
        ROOT / "docs/season/training-weather.csv",
        ROOT / "docs/season/calibration.json",
        ROOT / "models/autonomous_pilot/model.zip",
    ]
    lock = {f.relative_to(ROOT).as_posix(): digest(f) for f in sources}
    p = OUT / "lock.json"
    if p.exists() and json.loads(p.read_text()) != lock:
        raise ValueError("Changed training inputs")
    p.write_text(json.dumps(lock, indent=2) + "\n")
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        jobs = [pool.submit(train_one, (a, s)) for s in SEEDS for a in ARMS]
        for future in as_completed(jobs):
            rows.extend(future.result())
    rows.sort(key=lambda r: (r["name"], r["train_seed"], r["budget"]))
    (DOC / "training.json").write_text(json.dumps(dict(inputs=lock, runs=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    train(parser.parse_args().workers)
