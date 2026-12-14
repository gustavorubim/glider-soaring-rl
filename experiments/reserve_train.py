"""Train autonomous PPO with a staged task sampler and two independent reward terms."""

import argparse
import json
import math
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import torch
from autonomous import PPO, digest, frozen, make_vec, study
from full_pilot_bench import PACKAGE
from full_pilot_train import Monitor

from soaring_rl.envs.night_scenarios import (
    COMBINED,
    CURRICULUM_HARD,
    EASY,
    MANY,
    ORDINARY,
    SPARSE,
    WIND,
    NightTasks,
)
from soaring_rl.envs.task_generator import CURRICULUM_SPARSE

OUT = study.ROOT / "experiments/results/reserve-study"
REPORT = study.ROOT / "docs/reserve-study"
SEEDS = (151110000, 151120000, 151130000)
STEPS = 32 * 8192
ENVS = 4
# schedule, weak-turn cost, reserve protection
RECIPES = {
    "practice": ("parent", False, False),
    "mixed": ("mixed", False, False),
    "staged": ("staged", False, False),
    "weak": ("staged", True, False),
    "reserve": ("staged", False, True),
    "joint": ("staged", True, True),
}
PHASES = (
    NightTasks((EASY, EASY, ORDINARY, CURRICULUM_HARD), recovery_fraction=0.35),
    NightTasks((ORDINARY, MANY, SPARSE, WIND, CURRICULUM_HARD), recovery_fraction=0.20),
    NightTasks(
        (ORDINARY, SPARSE, WIND, COMBINED, CURRICULUM_SPARSE, CURRICULUM_HARD),
        recovery_fraction=0.10,
    ),
)
PARENT = json.loads((PACKAGE / "run.json").read_text())


def phase_index(steps):
    return min(2, steps * 3 * ENVS // STEPS)


def reserve_value(h):
    # Extra value for recovering toward a buffer. No extra credit above the buffer.
    return -80 * min(1, max(0, (700 - h) / 550)) ** 2


def weak_cost(alt, bank, angle, gain):
    if abs(angle) < math.radians(270) or abs(bank) < math.radians(15):
        return 0.0
    height_weight = min(1.0, max(0.0, (alt - 550) / 350))
    weakness = min(1.0, max(0.0, 1 - gain / (30 * 0.55)))
    return 0.12 * height_weight * weakness


def energy(s):
    return s.alt + s.airspeed**2 / 19.62


class TrainingFlight(gym.Wrapper):
    """Curriculum changes only at reset. No change to observations or controls."""

    def __init__(self, panel, arm):
        super().__init__(panel)
        self.schedule, self.weak, self.reserve = RECIPES[arm]
        self.steps = 0
        self.stats = Counter()
        self.phase = "parent"
        if self.schedule != "parent":
            self.unwrapped.task_sampler = self.sample

    def sample(self, rng):
        i = int(rng.integers(3)) if self.schedule == "mixed" else phase_index(self.steps)
        self.phase = str(i + 1)
        return PHASES[i](rng)

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        e = self.unwrapped
        self.stats["starts_" + self.phase] += 1
        self.stats["recovery"] += int(e.task_meta.get("recovery_launch", False))
        self.recent = deque([(energy(e.state), 0.0)], maxlen=31)
        self.angle = 0.0
        self.last = reserve_value(e.state.alt)
        self.breached = e.state.alt < 300
        return result

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        s = self.unwrapped.state
        self.steps += 1
        self.stats["steps_" + self.phase] += 1
        if self.weak:
            self.angle += s.yaw_rate
            self.recent.append((energy(s), self.angle))
            if len(self.recent) == 31:
                old, angle = self.recent[0]
                cost = weak_cost(s.alt, s.bank, self.angle - angle, energy(s) - old)
                reward -= cost
                self.stats["weak_cost"] += cost
                self.stats["charged_s"] += int(cost > 0)
        if self.reserve:
            value = reserve_value(s.alt)
            reward += value - self.last
            self.stats["reserve_change"] += value - self.last
            self.last = value
            if not self.breached and s.alt < 300:
                reward -= 12.0
                self.breached = True
                self.stats["breaches"] += 1
        return obs, reward, term, trunc, info


def training_env(arm):
    vec = make_vec(PARENT["settings"], training=True)
    inner = vec.venv.venv
    assert len(inner.envs) == ENVS
    inner.envs = [TrainingFlight(env, arm) for env in inner.envs]
    return vec


def config(arm, seed):
    return dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        recipe=list(RECIPES[arm]),
        source=digest(Path(__file__)),
        parent=PARENT["sha256"],
        guidance="off",
    )


def train(job):
    arm, seed = job
    settings = config(arm, seed)
    folder = OUT / f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "run.json"
    if record.exists():
        prior = json.loads(record.read_text())
        if prior["settings"] != settings or prior["sha256"] != digest(folder / "model.zip"):
            raise ValueError("Changed training run")
        return
    parent, _ = frozen(PACKAGE)
    vec = training_env(arm)
    try:
        model = PPO(
            "MlpPolicy",
            vec,
            n_steps=2048,
            batch_size=256,
            n_epochs=6,
            learning_rate=1e-5,
            gamma=0.995,
            device="cpu",
            seed=seed,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )
        model.policy.load_state_dict(parent.policy.state_dict())
        monitor = Monitor(folder)
        model.learn(total_timesteps=STEPS, callback=monitor)
        assert model.num_timesteps == STEPS and all(
            torch.isfinite(p).all() for p in model.policy.parameters()
        )
        stats = Counter()
        for env in vec.venv.venv.envs:
            stats.update(env.stats)
        assert sum(v for k, v in stats.items() if k.startswith("steps_")) == STEPS
        model.save(folder / "model.zip")
        record.write_text(
            json.dumps(
                dict(
                    settings=settings,
                    episodes=monitor.episodes,
                    exposure=stats,
                    sha256=digest(folder / "model.zip"),
                ),
                indent=2,
            )
            + "\n"
        )
        print(folder.name, "done", flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        list(pool.map(train, [(a, s) for s in SEEDS for a in RECIPES]))
