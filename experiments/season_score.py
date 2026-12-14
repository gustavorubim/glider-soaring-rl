"""Shared simulator audit and separated primary, challenge, stress and regression panels."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from cockpit_train import PACKAGE, digest, study
from day_extensions import divert
from day_train import COCKPIT, FlightView, load_cockpit, load_policy
from day_transfer import FAMILIES
from day_world import identity, parent
from season import CHALLENGES, EXTREMES, OUT, REPORT, ROOT, Sky, context, table
from season_train import RECIPES, SEEDS, checkpoint, lock, make_view

from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv

BASE = {"autonomous": 0, "cockpit": 0}
OFFSETS = dict(probability=372000000, validation=373000000, confirm=374000000, test=375000000)
RING = [(200 * math.cos(a), 200 * math.sin(a)) for a in np.arange(8) * math.pi / 4]


def launches(split):
    return [
        (day, OFFSETS[split] + i)
        for i, (day, (_, p, s)) in enumerate(table().items())
        if p and s == split
    ]


def tasks(stage, pick):
    if stage == "regression":
        for i, sky in enumerate(("changing", "shifted")):
            for j, family in enumerate(FAMILIES):
                for k in range(2):
                    for name, s in pick.items():
                        yield (
                            stage,
                            sky + "-" + family,
                            376000000 + i * 10000 + j * 100 + k,
                            "legacy",
                            name,
                            s,
                        )
        return
    split = stage if stage in OFFSETS else "test"
    for j, (day, seed) in enumerate(launches(split)):
        changes = {
            "challenge": [CHALLENGES[j % len(CHALLENGES)]],
            "stress": [EXTREMES[j % len(EXTREMES)]],
            "options": ["home", "nearest", "stationary"],
        }.get(stage, ["normal"])
        if stage == "stress" and j % 2:
            continue
        if stage == "stress":
            changes = [EXTREMES[(j // 2) % len(EXTREMES)]]
        for change in changes:
            for name, s in pick.items():
                yield stage, day, seed, change, name, s


def weights(name, s):
    return (
        {"autonomous": PACKAGE, "cockpit": COCKPIT}[name] / "model.zip"
        if name in BASE
        else checkpoint(name, s)
    )


@lru_cache(10)
def pilot(name, s, sha):
    path = weights(name, s)
    if digest(path) != sha:
        raise ValueError("Weights changed during scoring")
    if name == "autonomous":
        return parent(), "autonomous", "ppo"
    if name == "cockpit":
        return load_cockpit(), "residual", "balanced"
    strategy, arm = RECIPES[name]
    return load_policy(arm, path), strategy, arm


def flight_view(day, seed, change, strategy, arm):
    if change == "legacy":
        sky, family = day.split("-")
        env = SoaringEnv(task_sampler=NIGHT_LEVELS[family], sky_profile=sky, energy_exchange=True)
        return FlightView(env, strategy, arm)
    wx, p, _ = table()[day]
    if change == "stationary":
        return FlightView(Sky(p, wx, seed, mode="stationary"), strategy, arm, context(p, wx))
    return make_view(
        p, wx, seed, "normal" if change in ("home", "nearest") else change, strategy, arm
    )


class Turns:
    """Post-action measurements only. The policy cannot access these accumulators."""

    def __init__(self):
        self.net = self.circ = self.flat = self.in_turn = self.gain = self.near = self.actual = (
            self.speed
        ) = 0.0

    def end(self):
        if self.in_turn >= 20:
            self.circ += self.in_turn
            self.net += self.gain
            if self.gain <= 0:
                self.flat += self.in_turn
        self.in_turn = self.gain = 0.0

    def update(self, e, old, point):
        new = e.state
        self.speed += abs(new.airspeed - old.airspeed)
        if abs(old.bank) < math.radians(20):
            self.end()
            return
        self.in_turn += 1
        self.gain += new.alt - old.alt + (new.airspeed**2 - old.airspeed**2) / (2 * e.glider.G)
        if point is not None:
            x, y = point
            lift = max(0.0, e._current_thermal_lift)
            near = max([lift] + [e.thermals.get_lift(x + dx, y + dy, old.alt) for dx, dy in RING])
            if near > 1:
                self.near += near
                self.actual += lift

    def stats(self):
        self.end()
        return dict(
            turn_s=self.circ,
            flat_s=self.flat,
            turn_gain=self.net,
            near=self.near,
            actual=self.actual,
            speed_motion=self.speed,
        )


@torch.inference_mode()
def fly(job, sha):
    stage, day, seed, change, name, s = job
    model, strategy, arm = pilot(name, s, sha)
    view = flight_view(day, seed, change, strategy, arm)
    e = view.unwrapped
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    sky = identity(e) if change != "legacy" else audit.fp
    state = None
    dest = "course"
    turns = Turns()
    trace = []
    original = audit.waypoints
    while True:
        a = view.env.frame.panel
        if (
            change in ("home", "nearest")
            and dest == "course"
            and a.tick >= 300
            and a.altitude < 500
            and view.env.frame.nav.started
        ):
            dest = divert(audit, change, panel=view.env)
        if a.tick % view.cadence == 0:
            action, state = model.predict(obs, state=state, deterministic=True)
        old = e.state
        point = e.field_xy(old.x, old.y) if a.tick % 10 == 0 and change != "legacy" else None
        obs, _, term, trunc, info = audit.step(action)
        turns.update(e, old, point)
        if stage == "test" and a.tick % 5 == 0:
            trace.append((old.x, old.y, old.alt, old.bank))
        if term or trunc:
            break
    r = info["audit"]
    assert r["energy_error"] < 1e-6
    if change != "legacy" and dest == "course":
        assert abs(r["km"] - table()[day][1].km) < 1e-6
    if trace:
        np.savez_compressed(
            OUT / "traces" / f"{day}-{name}-{s}.npz", trace=np.float32(trace), route=original
        )
    audit.close()
    arrived = r["outcome"] == "finished"
    return dict(
        panel=stage,
        condition=day + "-" + change,
        day=day,
        seed=seed,
        change=change,
        name=name,
        train_seed=s,
        sky=sky,
        destination=dest,
        finish=int(arrived and dest == "course"),
        diverted=int(arrived and dest != "course"),
        **turns.stats(),
        **r,
    )


def selection(df):
    reps = BASE.copy()
    for name in RECIPES:
        data = df[df.name == name]
        group = data.groupby("train_seed")[["finish", "safe", "score_time"]].sum()
        assert set(group.index) == set(SEEDS)
        reps[name] = int(
            group.sort_values(
                ["finish", "safe", "score_time"], ascending=[False, False, True]
            ).index[1]
        )
    return reps


def jobs_for(stage):
    if stage in ("validation", "test"):
        return list(tasks(stage, BASE)) + [
            j for s in SEEDS for j in tasks(stage, dict.fromkeys(RECIPES, s))
        ]
    if stage in ("options", "probability"):
        return list(tasks(stage, BASE))
    reps = json.loads((REPORT / "representatives.json").read_text())
    assert reps == selection(pd.read_csv(REPORT / "validation.csv"))
    return list(tasks(stage, reps))


def inputs():
    files = ["weather.csv", "offers.csv", "calibration.json", "training-lock.json"]
    return {
        **lock(),
        **{k: digest(REPORT / k) for k in files},
        **{
            f: digest(ROOT / "experiments" / f)
            for f in ["season_score.py", "day_extensions.py", "season_weather.py"]
        },
    }


def freeze(jobs, stage):
    if lock() != json.loads((REPORT / "training-lock.json").read_text()):
        raise ValueError("Training lock mismatch")
    hashes = {}
    for name, s in sorted({j[-2:] for j in jobs}):
        path = weights(name, s)
        sha = digest(path)
        meta = path.parent / "run.json" if name in BASE else path.with_suffix(".json")
        assert sha == json.loads(meta.read_text())["sha256"]
        hashes[f"{name}-{s}"] = sha
    frozen = dict(inputs=inputs(), models=hashes, jobs=len(jobs))
    file = REPORT / f"{stage}.json"
    if file.exists():
        assert frozen == json.loads(file.read_text())
    else:
        file.write_text(json.dumps(frozen, indent=2) + "\n")
    return hashes


def run(stages, workers):
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in stages:
            start = time.monotonic()
            jobs = jobs_for(stage)
            assert jobs and len(set(jobs)) == len(jobs)
            hashes = freeze(jobs, stage)
            directory = OUT / stage
            directory.mkdir(exist_ok=True)
            results = []
            todo = {}
            for j in jobs:
                f = directory / ("-".join(map(str, j)) + ".json")
                if f.exists():
                    results.append(json.loads(f.read_text()))
                else:
                    future = pool.submit(fly, j, hashes[f"{j[-2]}-{j[-1]}"])
                    todo[future] = f
            print(stage, len(jobs), len(todo), "pending", flush=True)
            for future in as_completed(todo):
                row = future.result()
                results.append(row)
                path = todo[future]
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(path)
                if len(results) % 100 == 0:
                    print(stage, len(results), round(time.monotonic() - start), flush=True)
            df = pd.DataFrame(results).sort_values(["seed", "change", "name", "train_seed"])
            assert (
                df.groupby(["condition", "seed"])[["fingerprint", "sky"]]
                .nunique()
                .eq(1)
                .all()
                .all()
            )
            df.to_csv(REPORT / f"{stage}.csv", index=False)
            if stage == "validation":
                (REPORT / "representatives.json").write_text(
                    json.dumps(selection(df), indent=2) + "\n"
                )
            print(stage, df.groupby("name")[["finish", "safe"]].sum().T.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stages", nargs="+", choices=[*OFFSETS, "challenge", "stress", "regression", "options"]
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.stages, args.workers)
