"""Choose a frozen pilot every 32 seconds with one shared motor history."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from altair_score import ROOT, TESTS, digest, disturb, policy, regional, study
from day_train import FlightView, control
from stable_baselines3 import PPO
from stride_score import SEEDS, calendar
from venture_train import StrategicView
from verify_checkpoints import checkpoints

DOC = ROOT / "docs/relay"
OUT = ROOT / "experiments/results/relay"
ARMS = ("switch", "randomized")
TRAIN = (461000000, 462000000, 463000000)


@lru_cache(None)
def files():
    return checkpoints()


@lru_cache(None)
def experts(i):
    return [None] + [
        policy(n, s, *files()[n, s])[0]
        for n, s in [("cockpit", 0), ("strategic", SEEDS[i]), ("mixed", SEEDS[i])]
    ]


class Relay(StrategicView):
    def __init__(self, env, ctx, i):
        super().__init__(env, ctx)
        self.experts = experts(i)
        self.action_space = gym.spaces.Discrete(4)

    def observation(self, obs):
        self.x = super().observation(obs)
        return self.x

    @torch.no_grad()
    def step(self, action):
        tick = self.env.frame.panel.tick
        if tick % 32 == 0:
            self.index = int(action)
            self.choice = np.zeros(3, np.float32)
            if self.index >= 2:
                self.choice = self.experts[self.index].predict(self.x, deterministic=True)[0]
        if self.index != 1:
            return super().step(self.choice)
        if tick % 4 == 0:
            self.delta = self.experts[1].predict(self.x, deterministic=True)[0]
        cmd = control("balanced", self.cmd, self.delta)
        obs, r, t, u, info = self.env.step(cmd)
        return self.observation(obs), r, t, u, info


class Practice(gym.Env):
    def __init__(self, name, i):
        self.name, self.i = name, i
        self.count = 0
        self.steps = 0
        self.days = [r["day"] for r in calendar("train")]
        self.observation_space = FlightView.space("residual")
        self.action_space = gym.spaces.Discrete(4)
        self.view = None
        self.modes = {}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.view:
            self.view.close()
        j = TRAIN[self.i] + self.count
        self.count += 1
        rng = np.random.default_rng(j)
        d = str(rng.choice(self.days))
        assert d.startswith("2023")
        self.view = Relay(*regional(d, j, int(rng.choice([40, 60, 60, 80])), "normal"), self.i)
        mode = (
            str(rng.choice(["normal"] * 5 + list(TESTS))) if self.name == "randomized" else "normal"
        )
        if mode != "normal":
            disturb(self.view, j, mode)
        self.modes[mode] = self.modes.get(mode, 0) + 1
        return self.view.reset(seed=j)

    def step(self, a):
        total = 0.0
        for _ in range(32):
            x, r, t, u, info = self.view.step(a)
            total += r
            self.steps += 1
            if t or u:
                break
        return x, total, t, u, info


def path(n, i):
    return OUT / f"{n}-{TRAIN[i]}.zip"


def train(pair):
    n, i = pair
    env = Practice(n, i)
    model = PPO(
        "MlpPolicy",
        env,
        seed=TRAIN[i],
        n_steps=512,
        batch_size=128,
        n_epochs=6,
        gamma=0.985,
        device="cpu",
    )
    model.learn(4096)
    f = path(n, i)
    model.save(f)
    print(n, i, env.steps, flush=True)
    return dict(name=n, seed=TRAIN[i], seconds=env.steps, starts=env.modes, sha256=digest(f))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(6, initializer=study.B.one_thread) as pool:
        runs = list(pool.map(train, [(n, i) for n in ARMS for i in range(3)]))
    (DOC / "training.json").write_text(
        json.dumps(
            dict(protocol=digest(DOC / "protocol.md"), source=digest(Path(__file__)), runs=runs),
            indent=2,
        )
        + "\n"
    )
