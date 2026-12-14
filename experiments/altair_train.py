"""Direct 1 Hz PPO with CPU simulator workers and CUDA minibatch updates."""

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from altair_distill import BATCH, initial
from altair_samples import ARMS, BUDGET, DOC, OUT, ROOT, SEEDS, WIDTHS
from cockpit import WIDTH
from cockpit_train import PACKAGE, SimFeed, digest, study
from day_train import fallback_weather
from day_transfer import FAMILIES
from day_world import parent
from horizon import center
from pilot_inputs import base
from pilot_panel import PilotPanel
from season_train import Sky, context, draw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stride_train import source
from venture_plan import dates, load_grid, offer
from venture_score import StudySky

from soaring_rl.envs.glider_dynamics import GliderDynamics
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv

ENHANCED = ("instruments", "integrated")
POLAR = ("polar", "integrated")
ROLLOUT = 8192
LANES = 4


def space(name):
    return gym.spaces.Box(-10.0, 10.0, (8 * (WIDTH + 7 if name in ENHANCED else 88),), np.float32)


def polar_frame(f, nominal):
    a = f.panel
    sink = nominal.get_sink_rate(a.tas, a.bank, a.altitude)
    return replace(f, panel=replace(a, netto=a.gross + sink))


class Channels:
    """Only the indicated frame enters here. Replace netto before any filters or history."""

    def __init__(self, name, ctx):
        self.name = name
        self.ctx = ctx
        self.nominal = GliderDynamics()
        self.extra = SimFeed("visual") if name in ENHANCED else None

    def reset(self):
        if self.extra:
            self.extra.reset()

    def observe(self, f):
        if self.name in POLAR:
            f = polar_frame(f, self.nominal)
        signal = base(f)
        if self.extra:
            if self.ctx is None:
                self.ctx = np.float32(
                    [*fallback_weather(), f.nav.total / 60000, f.nav.deadline / 10800]
                )
            # Preserve all core readings, add time-stamped calculations and launch context.
            x = np.concatenate((signal, self.extra.observe(f)[63:], self.ctx))
        else:
            x = (*signal, *([0.0] * 25))
        return np.asarray(x, dtype=np.float32).clip(-10, 10)


class Direct(gym.ObservationWrapper):
    cadence = 1

    def __init__(self, e, name, ctx=None, outages=False):
        panel = PilotPanel(e, groups=(), outages=outages)
        self.feed = Channels(name, ctx)
        panel.pipeline = self.feed
        super().__init__(panel)
        self.observation_space = space(name)
        self.stack = np.zeros(self.observation_space.shape, np.float32)

    def reset(self, *, seed=None, **kwargs):
        self.stack.fill(0)
        if self.feed.extra:
            self.feed.extra.rng = np.random.default_rng([seed, 4417])
        return super().reset(seed=seed, **kwargs)

    def observation(self, x):
        self.stack[: -len(x)] = self.stack[len(x) :].copy()
        self.stack[-len(x) :] = x
        return self.stack.copy()


def regional(day, seed, km, change):
    p = replace(offer(day), km=km)
    return StudySky(p, seed, change), context(p, center(load_grid("forecast")[day]))


def legacy(sky, family):
    return SoaringEnv(task_sampler=NIGHT_LEVELS[family], sky_profile=sky, energy_exchange=True)


class Practice(gym.Env):
    def __init__(self, name, seed, lane):
        self.name, self.root, self.lane = name, seed, lane
        self.observation_space = space(name)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.i = 0
        self.starts = {}
        self.plane = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.plane:
            self.plane.close()
        i = self.i * LANES + self.lane
        self.i += 1
        j = self.root + i
        group = source("mixed", self.root, i)
        rng = np.random.default_rng([self.root, i, 432])
        outages = False
        if group == "season":
            wx, p, _, change, _ = draw(self.root, i)
            env = Sky(p, wx, j, change)
            ctx = context(p, wx)
            outages = change == "outage"
        elif group == "regional":
            d = str(rng.choice(dates("train")))
            env, ctx = regional(d, j, int(rng.choice([40, 60, 60, 80])), "normal")
        else:
            env = legacy(rng.choice(["changing", "shifted"]), rng.choice(FAMILIES))
            ctx = None
        self.starts[group] = self.starts.get(group, 0) + 1
        self.plane = Direct(env, self.name, ctx, outages)
        return self.plane.reset(seed=j)

    def step(self, a):
        return self.plane.step(a)

    def close(self):
        if self.plane:
            self.plane.close()


class HybridPPO(PPO):
    """Use the unmodified SB3 PPO loss. Copy updated weights back once per rollout."""

    def configure(self, device, progress):
        self.progress = progress
        self.learner = copy.deepcopy(self.policy).to(device)
        net = self.learner
        net.optimizer = net.optimizer_class(net.parameters(), lr=1e-5, **net.optimizer_kwargs)
        self.rollout_buffer.device = torch.device(device)
        self.fit_time = 0.0
        self.start = time.perf_counter()

    def train(self):
        actor = self.policy
        self.policy = self.learner
        clock = time.perf_counter()
        try:
            super().train()
            actor.load_state_dict(self.policy.state_dict())
        finally:
            self.policy = actor
        self.fit_time += time.perf_counter() - clock
        self.progress.write_text(
            f"{self.num_timesteps} {time.perf_counter() - self.start:.2f} {self.fit_time:.2f}\n"
        )


def warm_start(target, teacher):
    state = teacher.state_dict()
    for k, v in target.state_dict().items():
        if state[k].ndim == 2 and state[k].shape[1] == 704:
            # Padded legacy slots must not acquire meaning in the new wider observation.
            w = torch.zeros_like(v)
            w.reshape(v.shape[0], 8, -1)[:, :, :63] = state[k].reshape(v.shape[0], 8, 88)[:, :, :63]
            state[k] = w
    target.load_state_dict(state)
    x = np.random.default_rng(450000002).normal(size=(32, 8, 88)).astype("f")
    x[:, :, 63:] = 0
    y = np.ones((32, 8, target.observation_space.shape[0] // 8), dtype="f")
    y[:, :, :63] = x[:, :, :63]
    a = teacher.predict(x.reshape(32, -1), deterministic=True)[0]
    b = target.predict(y.reshape(32, -1), deterministic=True)[0]
    assert np.max(np.abs(a - b)) < 2e-5


def file(name, seed):
    return OUT / f"{name}-{seed}.zip"


def train_one(name, s, device):
    path = file(name, s)
    meta = path.with_suffix(".json")
    if meta.exists():
        record = json.loads(meta.read_text())
        assert digest(path) == record["sha256"]
        return record
    vec = DummyVecEnv([lambda i=i: Practice(name, s, i) for i in range(LANES)])
    w = WIDTHS.get(name, 256)
    model = HybridPPO(
        "MlpPolicy",
        vec,
        n_steps=ROLLOUT // LANES,
        batch_size=BATCH,
        n_epochs=6,
        learning_rate=1e-5,
        gamma=0.995,
        device="cpu",
        seed=s,
        policy_kwargs=dict(net_arch=dict(pi=[w, w], vf=[w, w])),
    )
    if name in WIDTHS:
        model.policy.load_state_dict(
            torch.load(initial(name, s), map_location="cpu", weights_only=True)
        )
    else:
        warm_start(model.policy, parent().policy)
    model.configure(device, path.with_suffix(".progress"))
    model.learn(BUDGET)
    assert model.num_timesteps == BUDGET and model._n_updates == 6 * BUDGET // ROLLOUT
    assert all(torch.isfinite(p).all() for p in model.policy.parameters())
    # Save inference weights with the trained optimizer, loadable by vanilla SB3.
    model.policy.optimizer.load_state_dict(model.learner.optimizer.state_dict())
    model.save(path, exclude=["learner", "progress", "start", "fit_time"])
    episodes = sum(e.i - 1 for e in vec.envs)
    record = dict(
        name=name,
        train_seed=s,
        width=w,
        device=device,
        steps=model.num_timesteps,
        updates=model._n_updates,
        inputs=model.observation_space.shape[0],
        episodes=episodes,
        elapsed=time.perf_counter() - model.start,
        fit_seconds=model.fit_time,
        sha256=digest(path),
        starts={
            k: sum(e.starts.get(k, 0) for e in vec.envs) for k in ("season", "regional", "legacy")
        },
    )
    meta.write_text(json.dumps(record, indent=2) + "\n")
    print(name, s, episodes, round(record["elapsed"]), flush=True)
    vec.close()
    return record


def train(workers, device):
    files = [
        Path(__file__),
        DOC / "protocol.md",
        DOC / "initial.json",
        PACKAGE / "model.zip",
        *(
            ROOT / "experiments" / (n + ".py")
            for n in (
                "altair_samples",
                "altair_distill",
                "pilot_panel",
                "pilot_inputs",
                "stride_train",
                "venture_score",
                "season_train",
                "cockpit_train",
                "cockpit",
            )
        ),
        *(
            ROOT / "docs/venture" / x
            for x in ("forecast.npz", "verification.npz", "inventory.json")
        ),
        ROOT / "docs/season/training-weather.csv",
        ROOT / "docs/season/calibration.json",
    ]
    lock = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    marker = OUT / "ppo.json"
    if marker.exists() and json.loads(marker.read_text()) != lock:
        raise ValueError("Changed inputs")
    marker.write_text(json.dumps(lock, indent=2) + "\n")
    for row in json.loads((DOC / "initial.json").read_text())["runs"]:
        assert digest(initial(row["name"], row["seed"])) == row["sha256"]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for future in as_completed(
            [pool.submit(train_one, n, s, device) for s in SEEDS for n in ARMS]
        ):
            rows.append(future.result())
    rows.sort(key=lambda r: (r["name"], r["train_seed"]))
    (DOC / "training.json").write_text(json.dumps(dict(inputs=lock, runs=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    train(args.workers, args.device)
