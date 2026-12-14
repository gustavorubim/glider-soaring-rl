"""Matched thermal alternatives. Only this offline data generator commands maneuvers."""

import argparse
import copy
import hashlib
import json
import math
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flight_eval import PANELS
from reserve_train import PACKAGE, PARENT, digest, frozen, make_vec, study

OUT = study.ROOT / "experiments/results/fork-flights"
REPORT = study.ROOT / "docs/fork-flights"
OPTIONS = ("normal", "leave", "one", "two", "height")
HORIZONS = (120, 480)
PREFIX = 24
LIMITS = {"teach": 4, "probe": 1}
# The common sampler balances task geometry without using performance outcomes.
BASES = {
    "teach": (161110000, 12),
    "probe": (163110000, 4),
    "validation": (166110000, 3),
    "test": (168110000, 10),
}


def courses(stage):
    base, n = BASES[stage]
    return [
        (panel, family, levels[family], seed, count)
        for i, (panel, (_, levels)) in enumerate(PANELS.items())
        for family, seed, count in study.launches(base + 1000000 * i, n, levels)
    ]


@lru_cache(maxsize=1)
def parent():
    return frozen(PACKAGE)[0]


def eligible(history, frame):
    a, n = frame.panel, frame.nav
    return (
        len(history) == 30
        and abs(a.bank) > math.radians(20)
        and n.started
        and n.distance > 1500
        and n.deadline - a.tick > HORIZONS[-1]
        and abs(sum(p.yaw_rate for p in history)) >= 1.5 * math.pi
        and max(p.gross for p in history) > 0.35
        and sum(p.gross for p in list(history)[-12:]) < 12 * 0.65
    )


class Alternative:
    """Bounded training probes using the same noisy cockpit feed as the parent."""

    def __init__(self, name, panel):
        self.name = name
        self.sign = 1 if panel.bank >= 0 else -1
        self.start = panel.altitude
        self.turn = 0.0
        self.elapsed = 0
        self.exit = None

    def command(self, frame):
        if self.name == "normal":
            return None
        a, n = frame.panel, frame.nav
        if self.elapsed:
            self.turn += self.sign * a.yaw_rate
        target = {"one": 1, "two": 2}.get(self.name, 0)
        waiting = (
            a.altitude < self.start + 80 if self.name == "height" else self.turn < target * math.tau
        )
        if self.exit is None and waiting and self.elapsed < 90:
            self.elapsed += 1
            return np.array([self.sign * 0.55, -0.30], np.float32)
        if self.exit is None:
            self.exit = self.elapsed
        if self.elapsed - self.exit >= 40:
            return None
        self.elapsed += 1
        cross = a.wind_e * math.cos(n.bearing) - a.wind_n * math.sin(n.bearing)
        aim = n.bearing - math.asin(max(-0.8, min(0.8, cross / 27)))
        err = math.remainder(aim - a.heading, math.tau)
        return np.array([np.clip(err * 1.2, -0.55, 0.55), 0.30], np.float32)


def advance(env, obs, action):
    new, _, term, trunc, info = env.step(action)
    obs[:, :-88] = obs[:, 88:].copy()
    obs[:, -88:] = new
    return term or trunc, info


def point(env):
    e = env.unwrapped
    s = e.state
    return (s.x, s.y, s.alt, s.airspeed, s.bank, e.task.distance_to_go(s.x, s.y), s.heading)


def utility(path, outcome, horizon):
    # Km of progress plus change in usable glide credit. No extra credit for
    # surplus above a 30:1 final glide. Penalize entering the reserve after the fork.
    def credit(r):
        return min(r[5] / 1000, 0.030 * (r[2] + (r[3] ** 2 - 24**2) / 19.62 - 300))

    a, b = path[0], path[-1]
    progress = (a[5] - b[5]) / 1000
    val = progress + 0.85 * (credit(b) - credit(a))
    if a[2] >= 300 and path[:, 2].min() < 300:
        val -= 4
    if outcome == "finished":
        val += 30 + (horizon + 1 - len(path)) * 0.025
    elif outcome in ("landed_out", "timeout"):
        val -= 30
    return float(val)


def clock_hash(env):
    e = env.unwrapped
    streams = (e.wind.rng, e._sensor_rng, e._weather_rng, env.env.rng)
    state = tuple(repr(r.bit_generator.state) for r in streams)
    return hashlib.sha256(
        repr(state).encode() + e.thermals._thermal_strength.tobytes() + e._drift_off.tobytes()
    ).hexdigest()


def branch(snapshot, name, full):
    env, obs = copy.deepcopy(snapshot)
    panel = env.env
    step = Alternative(name, panel.frame.panel)
    trace = [point(env)]
    actions = []
    frames = []
    result = {}
    clocks = {}
    policy = parent()
    while True:
        i = len(trace) - 1
        act = step.command(panel.frame)
        sample = i % 3 == 0 and i < 3 * PREFIX and (act is not None or name == "normal")
        if act is None:
            act = policy.predict(obs, deterministic=True)[0][0]
        if sample:
            frames.append(obs[0].copy())
            actions.append(act.copy())
        done, info = advance(env, obs, act)
        trace.append(point(env))
        t = i + 1
        if t in HORIZONS or done:
            record = info["audit"] if done else None
            outcome = record["outcome"] if record else "flying"
            path = np.array(trace)
            if t in HORIZONS:
                clocks[t] = clock_hash(env)
            for h in HORIZONS:
                if t == h or (done and t < h):
                    result[f"value_{h}"] = utility(path, outcome, h)
                    result[f"seconds_{h}"] = t
                    result[f"outcome_{h}"] = outcome
            if done or (t == HORIZONS[-1] and not full):
                break
    result.update(
        option=name,
        hold_s=(step.exit if step.exit is not None else step.elapsed),
        outcome=outcome,
        end_s=t,
        minimum=float(path[:, 2].min()),
        finish=int(outcome == "finished"),
        reserve=record["safe"] if done else None,
        cost=record["score_time"] if done else None,
        task_seconds=record["seconds"] if done else None,
    )
    return result, np.asarray(frames), np.asarray(actions), path, clocks


def fork(env, obs, full):
    snap = (env, obs)
    before = clock_hash(env)
    results = [branch(snap, k, full) for k in OPTIONS]
    assert clock_hash(env) == before
    for h in HORIZONS:
        assert len({x[4][h] for x in results if h in x[4]}) <= 1
    assert all(np.array_equal(x[1][0], obs[0]) for x in results)
    return results


def pack(results):
    inputs = np.zeros((len(OPTIONS), PREFIX, 704), np.float32)
    commands = np.zeros((len(OPTIONS), PREFIX, 2), np.float32)
    valid = np.zeros((len(OPTIONS), PREFIX), bool)
    for k, (_, x, u, _, _) in enumerate(results):
        inputs[k, : len(x)] = x
        commands[k, : len(u)] = u
        valid[k, : len(u)] = True
    return inputs, commands, valid


@torch.inference_mode()
def collect(job):
    stage, case = job
    panel, family, level, seed, n = case
    folder = OUT / stage
    file = folder / f"{seed}.json"
    if file.exists():
        return json.loads(file.read_text())
    vec = make_vec(PARENT["settings"], level, panel)
    env = vec.venv.venv.envs[0]
    policy = parent()
    history = deque(maxlen=30)
    rows = []
    examples = []
    anchor = []
    check = None
    next_t = 30
    try:
        vec.seed(seed)
        obs = vec.reset()
        assert len(env.waypoints) == n + 2
        while True:
            frame = env.env.frame
            a = frame.panel
            t = a.tick
            if t % 40 == 0:
                anchor.append(obs[0].copy())
            history.append(a)
            if t >= next_t and len(examples) < LIMITS[stage] and eligible(history, frame):
                results = fork(env, obs, stage == "probe")
                check = results[0][3]
                start = t
                next_t = t + 600
                examples.append(pack(results))
                for result, _, _, _, _ in results:
                    rows.append(
                        dict(
                            stage=stage,
                            panel=panel,
                            condition=family,
                            level=level,
                            seed=seed,
                            fingerprint=env.fp,
                            tick=t,
                            altitude=a.altitude,
                            climb=sum(p.gross for p in list(history)[-12:]) / 12,
                            remaining=frame.nav.remaining,
                            **result,
                        )
                    )
                if stage == "probe":
                    np.savez_compressed(
                        folder / f"trace-{seed}.npz",
                        wp=np.asarray(env.waypoints),
                        **{k: r[3] for k, r in zip(OPTIONS, results, strict=True)},
                    )
            done, info = advance(env, obs, policy.predict(obs, deterministic=True)[0][0])
            if check is not None:
                i = t + 1 - start
                assert tuple(check[i]) == point(env)
                if i == len(check) - 1:
                    if stage == "probe":
                        assert done
                    check = None
            if done or (len(examples) == LIMITS[stage] and check is None):
                assert check is None
                break
        if examples:
            x, u, mask = (np.stack(v) for v in zip(*examples, strict=True))
            np.savez_compressed(
                folder / f"{seed}.npz", obs=x, act=u, valid=mask, anchor=np.asarray(anchor)
            )
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(file)
        return rows
    finally:
        vec.close()


def generate(stage, workers):
    folder = OUT / stage
    folder.mkdir(exist_ok=True, parents=True)
    token = digest(Path(__file__)) + digest(PACKAGE / "model.zip")
    stamp = folder / "lock"
    if stamp.exists() and stamp.read_text() != token:
        raise ValueError("Use a clean teaching directory")
    stamp.write_text(token)
    jobs = [(stage, c) for c in courses(stage)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for i, f in enumerate(as_completed([pool.submit(collect, j) for j in jobs]), 1):
            rows.extend(f.result())
            if i % 20 == 0:
                print(stage, i, len(rows) // len(OPTIONS), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "tick", "option"])
    assert df.groupby(["seed", "tick"]).option.nunique().eq(len(OPTIONS)).all()
    REPORT.mkdir(exist_ok=True, parents=True)
    df.to_csv(REPORT / f"{stage}.csv", index=False)
    print(stage, df.seed.nunique(), len(df) // len(OPTIONS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["teach", "probe"])
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    generate(args.stage, args.workers)
