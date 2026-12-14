"""Autonomous adaptation on a common frozen 1 Hz policy. No privileged policy inputs."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from cockpit import WIDTH
from cockpit_train import CockpitPanel, digest
from day_world import CHOICES, OUT, REPORT, Day, Motor, archive, forecast, study
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise

METHODS = ("ppo", "lstm", "sac", "td3", "balanced", "recovery", "both", "manager")
SEEDS = (321000000, 322000000, 323000000)
BUDGET = 131072
ALGO = dict(ppo=PPO, lstm=RecurrentPPO, td3=TD3, manager=PPO)


def period(arm):
    return 32 if arm == "manager" else 4


def context(case):
    u, v, z, c, q = forecast(case)
    return np.float32([u / 10, v / 10, z / 2000, c, q / 500, case[4] / 60, (21 - case[3]) / 3])


def inputs(obs, cmd, ctx):
    return np.concatenate((obs, cmd, ctx)).astype(np.float32, copy=False)


def control(arm, cmd, choice):
    # The manager picks a turning gain and cruise-speed offset. Its tactical
    # motor still determines turn direction and the time to roll out at 1 Hz.
    if arm == "manager":
        bank = cmd[0] * (1 + 0.16 * choice[0])
        speed = cmd[1] + 0.20 * choice[1] * (1 - abs(cmd[0]))
    else:
        bank = cmd[0] + 0.055 * choice[0]
        speed = cmd[1] + 0.16 * choice[1]
    return np.float32([bank, speed]).clip(-1, 1)


def event(a, b):
    if min(a.altitude, b.altitude) < 400:
        return 1
    if abs(a.bank) > 0.35 and b.altitude <= a.altitude:
        return 2
    if abs(a.bank) > 0.35 and abs(b.bank) < 0.25 and b.altitude > a.altitude:
        return 3
    return 0


class Balanced(ReplayBuffer):
    """Half uniform. Split the rest across available rare transition classes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1 and not self.optimize_memory_usage
        self.labels = np.zeros(self.buffer_size, np.uint8)
        self.draws = np.zeros(4, int)

    def add(self, obs, next_obs, action, reward, done, infos):
        self.labels[self.pos] = infos[0]["event"]
        super().add(obs, next_obs, action, reward, done, infos)

    def sample(self, batch_size, env=None):
        n = self.size()
        ids = np.random.randint(n, size=batch_size)
        groups = [np.flatnonzero(self.labels[:n] == i) for i in range(1, 4)]
        valid = [g for g in groups if len(g)]
        if valid:
            for g, part in zip(
                valid, np.array_split(np.arange(batch_size // 2), len(valid)), strict=True
            ):
                ids[part] = np.random.choice(g, len(part))
        self.draws += np.bincount(self.labels[ids], minlength=4)
        return self._get_samples(ids, env=env)


class Practice(gym.Env):
    def __init__(self, arm, seed):
        self.arm, self.root = arm, seed
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (WIDTH + 9,), np.float32)
        self.count = self.seconds = self.decisions = self.drills = self.finishes = self.ends = 0
        self.events = np.zeros(4, int)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.count = 0
        j = self.root + self.count
        rng = np.random.default_rng([j, 917])
        days = list(archive()["development"])
        case = ("development", days[rng.integers(len(days))], j, *CHOICES[rng.integers(4)])
        self.ctx = context(case)
        self.motor = Motor()
        env = Day(case)
        if self.arm in ("both", "recovery") and rng.random() < max(0, 0.8 - self.seconds / BUDGET):
            sampler = env.task_sampler
            env.task_sampler = lambda r: dict(sampler(r), recovery_launch=True)
            self.drills += 1
        self.plane = CockpitPanel(env, "visual")
        obs, _ = self.plane.reset(seed=j)
        self.cmd = self.motor.read(self.plane.frame)
        self.count += 1
        return inputs(obs, self.cmd, self.ctx), {}

    def step(self, action):
        start = self.plane.frame.panel
        reward = 0.0
        for _ in range(period(self.arm)):
            obs, r, term, trunc, _ = self.plane.step(control(self.arm, self.cmd, action))
            self.cmd = self.motor.read(self.plane.frame)
            reward += r
            self.seconds += 1
            if term or trunc:
                self.finishes += int(self.plane.unwrapped.task.finished)
                self.ends += 1
                break
        label = event(start, self.plane.frame.panel)
        self.events[label] += 1
        self.decisions += 1
        return inputs(obs, self.cmd, self.ctx), reward / 25, term, trunc, {"event": label}


def create(env):
    arm = env.arm
    algo = ALGO.get(arm, SAC)
    kw = dict(
        seed=env.root,
        device="cpu",
        gamma=0.998 ** period(arm),
        learning_rate=0.0003,
        policy_kwargs=dict(net_arch=[64, 64]),
    )
    if algo in (PPO, RecurrentPPO):
        recurrent = algo is RecurrentPPO
        if recurrent:
            kw["policy_kwargs"]["lstm_hidden_size"] = 64
        kw["policy_kwargs"]["log_std_init"] = -0.7
        return algo(
            "MlpLstmPolicy" if recurrent else "MlpPolicy",
            env,
            **kw,
            n_steps=256 if arm == "manager" else 512,
            n_epochs=4,
            batch_size=128,
        )
    if algo is TD3:
        kw["action_noise"] = NormalActionNoise(np.zeros(2), np.full(2, 0.25))
    elif arm in ("balanced", "both"):
        kw["replay_buffer_class"] = Balanced
    return algo(
        "MlpPolicy",
        env,
        **kw,
        buffer_size=32768,
        batch_size=128,
        learning_starts=512,
        train_freq=8,
        gradient_steps=2,
    )


def train(job):
    arm, s = job
    path = OUT / f"{arm}-{s}.zip"
    t = time.monotonic()
    cpu = time.process_time()
    env = Practice(arm, s)
    model = create(env)
    model.learn(BUDGET // period(arm))
    assert env.decisions * period(arm) == BUDGET
    model.save(path)
    result = dict(
        arm=arm,
        train_seed=s,
        seconds=env.seconds,
        decisions=env.decisions,
        episodes=env.ends,
        finishes=env.finishes,
        drills=env.drills,
        observed=env.events.tolist(),
        sampled=getattr(getattr(model, "replay_buffer", None), "draws", np.zeros(4, int)).tolist(),
        updates=model._n_updates,
        wall=round(time.monotonic() - t, 2),
        cpu=round(time.process_time() - cpu, 2),
        sha256=digest(path),
        source=digest(Path(__file__)),
    )
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result


@lru_cache(maxsize=24)
def load(arm, s):
    # Spawned training workers may have serialized the class under __mp_main__.
    custom = {"replay_buffer_class": Balanced} if arm in ("both", "balanced") else {}
    return ALGO.get(arm, SAC).load(OUT / f"{arm}-{s}.zip", device="cpu", custom_objects=custom)


def decision(arm, s, case):
    model = load(arm, s)
    ctx = context(case)
    state = choice = None

    def choose(obs, cmd, t):
        nonlocal state, choice
        if t % period(arm) == 0:
            choice, state = model.predict(inputs(obs, cmd, ctx), state=state, deterministic=True)
        return control(arm, cmd, choice)

    return choose


def smoke():
    study.B.one_thread()
    for a in METHODS:
        env = Practice(a, SEEDS[0])
        model = create(env)
        model.learn(768 if a != "manager" else 256)
        print(a, env.seconds, model._n_updates, flush=True)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    records = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        jobs = [
            pool.submit(train, (a, s))
            for a in ("lstm", "both", "balanced", "sac", "recovery", "td3", "ppo", "manager")
            for s in SEEDS
        ]
        for j in as_completed(jobs):
            r = j.result()
            print(r["arm"], r["train_seed"], r["wall"], r["seconds"], flush=True)
            records.append(r)
    manifest = dict(
        wall=round(time.monotonic() - start, 2),
        torch=torch.__version__,
        budget=BUDGET,
        runs=sorted(records, key=lambda r: (r["arm"], r["train_seed"])),
    )
    (REPORT / "training.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    smoke() if args.smoke else main(args.workers)
