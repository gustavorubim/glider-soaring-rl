"""Matched strategic PPO transfer and pilot-only thermal prospect experiments."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from cockpit import polar
from cockpit_train import digest, study
from day_train import create
from day_transfer import FAMILIES
from day_world import parent
from horizon import center
from season_train import ROOT, SEEDS, Sky, context, draw
from venture_plan import dates, load_grid, offer
from venture_score import StudySky
from venture_train import STEPS, StrategicView, StrategyTraining, checkpoint

from soaring_rl.envs.clouds import CELL_M, FWD0_M, GRID, SCALE
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv

DOC = ROOT / "docs/stride"
OUT = ROOT / "experiments/results/stride"
ARMS = ("mixed", "predictive", "combined")
BUDGET = STEPS[-1]
RIGHT = np.tile((np.arange(GRID) - GRID // 2) * CELL_M, GRID)
FWD = np.repeat(FWD0_M + CELL_M * np.arange(GRID), GRID)
RANGE = np.hypot(FWD, RIGHT)
SECTORS = (RIGHT < 0, RIGHT == 0, RIGHT > 0)


def prospects(frame):
    """Rank apparent clouds by a two-minute climb minus off-course and reserve costs.
    The drift fraction, decay and climb discount are simulator hypotheses.
    """
    a, n = frame.panel, frame.nav
    if not frame.clouds:
        return np.zeros(12, dtype=np.float32)
    cue = np.asarray(frame.clouds)
    # Target drifts at 70% of sensed wind. Intercept in its moving frame.
    sh, ch = np.sin(a.heading), np.cos(a.heading)
    east, north = FWD * sh + RIGHT * ch, FWD * ch - RIGHT * sh
    we, wn = a.wind_e, a.wind_n
    v = np.clip(a.tas, 22, 34)
    tail = 0.3 * (we * east + wn * north) / np.maximum(RANGE, 1)
    air2 = v * v - 0.09 * (we * we + wn * wn) + tail * tail
    closing = tail + np.sqrt(np.maximum(0, air2))
    t = RANGE / np.maximum(1, closing)
    x, y = east + 0.7 * we * t, north + 0.7 * wn * t
    detour = (
        np.hypot(x, y)
        + np.hypot(x - n.distance * np.sin(n.bearing), y - n.distance * np.cos(n.bearing))
        - n.distance
    )
    p, q, r = polar()
    sink = (p * v + q) * v + r
    margin = a.altitude - 300 - sink * t
    lift = 0.65 * SCALE * np.arctanh(np.clip(cue, 0, 0.995)) * np.exp(-t / 600)
    value = 120 * (lift - 0.85) - sink * detour / v + np.minimum(margin, 0)
    valid = (
        (cue > 0.05) & (FWD > 0) & (air2 > 0) & (closing > 1) & (t < 420) & (margin > n.floor - 300)
    )
    out = []
    for group in SECTORS:
        eligible = valid & group
        if eligible.any():
            j = np.argmax(np.where(eligible, value, -np.inf))
            out.extend([value[j] / 200, t[j] / 180, margin[j] / 600, lift[j] / 2])
        else:
            out.extend([0] * 4)
    return np.clip(out, -10, 10).astype(np.float32)


class ProspectView(StrategicView):
    def __init__(self, env, case=None):
        super().__init__(env, case)
        self.observation_space = gym.spaces.Box(
            -10.0, 10.0, (self.observation_space.shape[0] + 12,), np.float32
        )

    def observation(self, obs):
        current = super().observation(obs)
        if self.env.frame.panel.tick % self.cadence == 0:
            self.extra = prospects(self.env.frame)
        return np.concatenate((current, self.extra))


def plane(name, day, seed, change, km):
    if change == "legacy":
        sky, family = day.split("-")
        env = SoaringEnv(task_sampler=NIGHT_LEVELS[family], sky_profile=sky, energy_exchange=True)
        ctx = None
    else:
        p = replace(offer(day), km=km)
        env = StudySky(p, seed, change)
        ctx = context(p, center(load_grid("forecast")[day]))
    cls = ProspectView if name in ("predictive", "combined") else StrategicView
    return cls(env, ctx)


def source(recipe, seed, i):
    if recipe in ("predictive", "strategic"):
        return "season"
    order = np.random.default_rng([seed, i // 10, 431]).permutation(10)
    return (("season",) * 4 + ("regional",) * 3 + ("legacy",) * 3)[order[i % 10]]


class Transfer(StrategyTraining):
    def __init__(self, seed, recipe):
        super().__init__(seed)
        self.recipe = recipe
        if recipe in ("predictive", "combined"):
            self.observation_space = gym.spaces.Box(
                -10.0, 10.0, (self.observation_space.shape[0] + 12,), np.float32
            )

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.count = 0
        i = self.count
        j = self.root + i
        group = source(self.recipe, self.root, i)
        rng = np.random.default_rng([self.root, i, 432])
        if group == "season":
            wx, p, _, change, _ = draw(self.root, i)
            cls = ProspectView if self.recipe in ("predictive", "combined") else StrategicView
            self.plane = cls(Sky(p, wx, j, change), context(p, wx))
            self.plane.env.outages = change == "outage"
        elif group == "regional":
            d = str(rng.choice(dates("train")))
            self.plane = plane(self.recipe, d, j, "normal", int(rng.choice([40, 60, 60, 80])))
        else:
            scenario = f"{rng.choice(['changing', 'shifted'])}-{rng.choice(FAMILIES)}"
            self.plane = plane(self.recipe, scenario, j, "legacy", 0)
        self.sky_counts[group] = self.sky_counts.get(group, 0) + 1
        self.count += 1
        return self.plane.reset(seed=j)


def path(name, s):
    return OUT / f"{name}-{s}.zip"


def train_one(name, s):
    parent.cache_clear()
    f = path(name, s)
    if not f.with_suffix(".json").exists():
        env = Transfer(s, name)
        model = create(env)
        model.learn(BUDGET // env.cadence)
        assert env.decisions * env.cadence == BUDGET
        model.save(f)
        data = dict(
            name=name,
            train_seed=s,
            seconds=env.seconds,
            episodes=env.ends,
            starts=env.sky_counts,
            updates=model._n_updates,
            sha256=digest(f),
        )
        f.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
    row = json.loads(f.with_suffix(".json").read_text())
    assert row["sha256"] == digest(f)
    print(name, s, row["starts"], flush=True)
    return row


def train(workers, rebuild):
    OUT.mkdir(exist_ok=True, parents=True)
    old = json.loads((ROOT / "docs/venture/training.json").read_text())
    files = [
        DOC / "protocol.md",
        Path(__file__),
        *(ROOT / x for x in old["inputs"]),
        *(
            ROOT / "experiments" / f"{n}.py"
            for n in ("venture_score", "venture_plan", "horizon", "cockpit", "venture_train")
        ),
        *(
            ROOT / "docs/venture" / n
            for n in ("training.json", "forecast.npz", "verification.npz", "inventory.json")
        ),
    ]
    lock = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    marker = OUT / "train.json"
    if marker.exists() and json.loads(marker.read_text()) != lock:
        raise ValueError("Training inputs changed")
    marker.write_text(json.dumps(lock, indent=2) + "\n")
    rows = []
    arms = list(ARMS)
    if rebuild:
        arms.append("strategic")
    else:
        for s in SEEDS:
            ref = next(
                r
                for r in old["runs"]
                if r["name"] == "strategic" and r["train_seed"] == s and r["budget"] == BUDGET
            )
            assert digest(checkpoint("strategic", s, BUDGET)) == ref["sha256"]
            rows.append(dict(ref, reused=True))
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for future in as_completed([pool.submit(train_one, n, s) for s in SEEDS for n in arms]):
            rows.append(future.result())
    rows.sort(key=lambda r: (r["name"], r["train_seed"]))
    (DOC / "training.json").write_text(json.dumps(dict(inputs=lock, runs=rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    train(args.workers, args.rebuild)
