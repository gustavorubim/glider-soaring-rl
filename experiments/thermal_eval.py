"""Matched qualification. Flight state logged here is unavailable to the network."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from flight_eval import PANELS
from thermal_skills import (
    BASE_RUN,
    MASKS,
    OUT,
    PACKAGE,
    REPORT,
    SEEDS,
    configuration,
    digest,
    environment,
    frozen,
    run_id,
    study,
)

JOBS = [("baseline", 0)] + [(a, s) for a in MASKS for s in SEEDS]
X, Y, ALT, TAS, BANK, YAW, LIFT, REMAIN, HEADING = range(9)


def launches(stage):
    base, count = {"validation": (142110000, 2), "test": (144110000, 10)}[stage]
    return [
        (panel, family, levels[family], seed, n)
        for j, (panel, (_, levels)) in enumerate(PANELS.items())
        for family, seed, n in study.launches(base + 1000000 * j, count, levels)
    ]


def circle_runs(log):
    """Half-open zero-based intervals in per-step arrays (excluding launch)."""
    yaw = log[1:, YAW]
    direction = np.where(
        (abs(log[1:, BANK]) >= math.radians(15)) & (abs(yaw) > 1e-8), np.sign(yaw), 0
    )
    edges = np.flatnonzero(np.diff(np.r_[0, direction, 0]))
    return [
        (int(i), int(j))
        for i, j in zip(edges, edges[1:])
        if direction[i] and abs(yaw[i:j].sum()) >= 1.5 * math.pi
    ]


def analyze(log):
    energy = log[:, ALT] + log[:, TAS] ** 2 / 19.62
    n = len(log) - 1
    circling = np.zeros(n, dtype=bool)
    runs = circle_runs(log)
    for i, j in runs:
        circling[i:j] = True
    lift = log[1:, LIFT]
    good = (lift >= 1.5) & (log[1:, ALT] < 1100)
    # Only the onset of a sustained encounter can start an opportunity.
    opportunities = captures = next_allowed = 0
    for i in np.flatnonzero(good & ~np.r_[False, good[:-1]]):
        if (
            i < next_allowed
            or i + 4 > n
            or not good[i : i + 4].all()
            or circling[max(0, i - 20) : i].any()
        ):
            continue
        opportunities += 1
        next_allowed = i + 60
        j = min(n, i + 60)
        if circling[i:j].sum() >= 12 and energy[j] - energy[i] >= 15:
            captures += 1
    exits = weak = returns = 0
    progress = 0.0
    for i, j in runs:
        if energy[j] - energy[i] < 20 or j + 60 > n:
            continue
        exits += 1
        weak += int(energy[j] <= energy[max(i, j - 15)])
        returns += int(circling[j : j + 60].any())
        progress += log[j, REMAIN] - log[j + 60, REMAIN]
    return dict(
        opportunities=opportunities,
        captures=captures,
        runs=len(runs),
        circled=int(circling.sum()),
        lift_sum=float(lift[circling].sum()),
        gain_sum=float(np.diff(energy)[circling].sum()),
        exits=exits,
        weak=weak,
        returns=returns,
        progress_m=float(progress),
    )


class Recorder(gym.Wrapper):
    def sample(self, lift, remaining):
        s = self.unwrapped.state
        self.log.append(
            (s.x, s.y, s.alt, s.airspeed, s.bank, s.yaw_rate, lift, remaining, s.heading)
        )

    def reset(self, **kw):
        result = super().reset(**kw)
        self.log = []
        e = self.unwrapped
        self.sample(0.0, e.task.distance_to_go(e.state.x, e.state.y))
        return result

    def step(self, action):
        obs, r, terminal, truncated, info = super().step(action)
        self.sample(self.unwrapped._current_thermal_lift, info["distance_to_go"])
        if terminal or truncated:
            self.completed = np.array(self.log), np.array(self.env.waypoints)
        return obs, r, terminal, truncated, info


@lru_cache(maxsize=16)
def load(arm, seed):
    folder = PACKAGE if arm == "baseline" else OUT / run_id(arm, seed)
    model, settings = frozen(folder)
    if arm != "baseline" and settings != configuration(arm, seed):
        raise ValueError(f"Unexpected recipe in {folder}")
    return model


@torch.inference_mode()
def fly(arm, train_seed, case):
    panel, family, level, seed, n = case
    policy = load(arm, train_seed)
    vec = environment(arm, level, panel)
    inner = vec.venv.venv
    recorder = Recorder(inner.envs[0])
    inner.envs[0] = recorder
    try:
        vec.seed(seed)
        obs = vec.reset()
        while True:
            action = policy.predict(obs, deterministic=True)[0]
            obs, _, done, (info,) = vec.step(action)
            if done[0]:
                break
        audit = info["audit"]
        log, wp = recorder.completed
        stats = analyze(log)
        assert len(wp) == n + 2 and len(log) == audit["seconds"] + 1
        assert stats["circled"] == audit["circle_s"] and audit["energy_error"] < 1e-6
        row = dict(
            arm=arm,
            train_seed=train_seed,
            panel=panel,
            condition=family,
            level=level,
            seed=seed,
            finish=int(audit["outcome"] == "finished"),
            **audit,
            **stats,
        )
        return row, log, wp
    finally:
        vec.close()


def worker(job):
    stage, arm, train_seed, case = job
    path = OUT / stage / f"{run_id(arm, train_seed)}-{case[3]}.json"
    if path.exists():
        row = json.loads(path.read_text())
        assert (
            row["arm"],
            row["train_seed"],
            row["panel"],
            row["condition"],
            row["level"],
            row["seed"],
        ) == (arm, train_seed, *case[:4])
    else:
        row, _, _ = fly(arm, train_seed, case)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row))
        temp.replace(path)
    return row


def selection(df):
    rank = df[df.arm != "baseline"].groupby(["arm", "train_seed"], as_index=False).score_time.mean()
    reps = {
        name: int(g.sort_values(["score_time", "train_seed"]).iloc[1].train_seed)
        for name, g in rank.groupby("arm")
    }
    pooled = (
        df[~df.arm.isin(["baseline", "practice"])]
        .groupby("arm", as_index=False)
        .agg(cost=("score_time", "mean"), reserve=("safe", "sum"))
    )
    winner = (
        pooled.sort_values(["cost", "reserve", "arm"], ascending=[True, False, True]).iloc[0].arm
    )
    return dict(nominee=winner, representatives=reps)


def freeze():
    hashes = {"baseline": digest(PACKAGE / "model.zip")}
    assert hashes["baseline"] == BASE_RUN["sha256"]
    for arm, s in JOBS[1:]:
        folder = OUT / run_id(arm, s)
        r = json.loads((folder / "run.json").read_text())
        assert r["settings"] == configuration(arm, s) and r["sha256"] == digest(
            folder / "model.zip"
        )
        hashes[folder.name] = r["sha256"]
    return dict(
        hashes=hashes, scorer=digest(Path(__file__)), protocol=digest(REPORT / "protocol.md")
    )


def execute(stage, workers):
    folder = OUT / stage
    folder.mkdir(exist_ok=True, parents=True)
    lock = freeze()
    choice = REPORT / "selection.json"
    if stage == "test":
        assert json.loads(choice.read_text()) == {
            **lock,
            **selection(pd.read_csv(REPORT / "validation.csv")),
        }
    stamp = folder / "lock"
    if stamp.exists() and json.loads(stamp.read_text()) != lock:
        raise ValueError("Changed model or protocol. Use a clean results directory.")
    stamp.write_text(json.dumps(lock))
    jobs = [(stage, a, s, c) for c in launches(stage) for a, s in JOBS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for f in as_completed([pool.submit(worker, j) for j in jobs]):
            rows.append(f.result())
            if len(rows) % 100 == 0:
                print(stage, len(rows), len(jobs), flush=True)
    df = pd.DataFrame(rows).sort_values(["panel", "condition", "seed", "arm", "train_seed"])
    assert len(rows) == len(jobs) and not df.duplicated(["seed", "arm", "train_seed"]).any()
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / f"{stage}.csv", index=False)
    print(df.groupby("arm")[["finish", "safe", "score_time"]].mean(), flush=True)
    if stage == "validation":
        decision = {**lock, **selection(df)}
        print(decision["nominee"], decision["representatives"], flush=True)
        choice.write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "test", "both"])
    parser.add_argument("--workers", type=int, default=19)
    args = parser.parse_args()
    for name in ["validation", "test"] if args.stage == "both" else [args.stage]:
        execute(name, args.workers)
