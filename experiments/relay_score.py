"""Frozen evaluation using new draws on previously studied Florida dates."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from altair_score import REFS, fly, identity
from relay_train import (
    ARMS,
    DOC,
    PPO,
    ROOT,
    SEEDS,
    TRAIN,
    Relay,
    calendar,
    digest,
    disturb,
    files,
    path,
    regional,
    study,
)


def tasks():
    plan = pd.read_csv(ROOT / "docs/altair/schedule.csv", dtype={"day": str})
    for d, k in plan.query("km>0")[["day", "km"]].values:
        for panel, offset in [("normal", 465), ("normal", 466), ("joint", 465)]:
            yield panel, d, offset * 1000000 + int(d[4:]), int(k)
    for r in calendar("confirm"):
        if r["launch"]:
            yield "confirm", r["day"], 464000000 + int(r["day"][4:]), 60


class Decode(gym.ActionWrapper):
    def action(self, a):
        return int(np.argmax(a))


@lru_cache(None)
def model(n, i):
    rec = json.loads((DOC / "training.json").read_text())
    f = path(n, i)
    assert digest(f) == next(
        r["sha256"] for r in rec["runs"] if r["name"] == n and r["seed"] == TRAIN[i]
    )
    return PPO.load(f, device="cpu")


@torch.inference_mode()
def run(job):
    p, d, j, k, n, i = job
    if n in REFS:
        s = 0 if n in REFS[:2] else SEEDS[i]
        return fly((p, d, j, "normal", k, n, s), *files()[n, s])
    env, ctx = regional(d, j, k, "normal")
    view = Relay(env, ctx, i)
    if p == "joint":
        disturb(view, j, p)
    audit = study.AuditedFlight(Decode(view), zero_reward=True)
    x, _ = audit.reset(seed=j)
    sky = identity(env)
    counts = np.zeros(4, int)
    changes = 0
    last = None
    net = model(n, i)
    while True:
        if env.step_count % 32 == 0:
            a = int(net.predict(x, deterministic=True)[0])
            counts[a] += 1
            changes += int(last is not None and last != a)
            last = a
            cmd = np.eye(4, dtype=np.float32)[a]
        x, _, t, u, info = audit.step(cmd)
        if t or u:
            break
    r = info["audit"]
    audit.close()
    return dict(
        panel=p,
        day=d,
        seed=j,
        declared=k,
        name=n,
        train_seed=TRAIN[i],
        sky=sky,
        finish=int(r["outcome"] == "finished"),
        changes=changes,
        **dict(zip(REFS, counts, strict=True)),
        **r,
    )


if __name__ == "__main__":
    stage = sys.argv[1]
    assert stage in ("controls", "switches")
    names = REFS if stage == "controls" else ARMS
    jobs = [(*t, n, i) for t in tasks() for n in names for i in range(1 if n in REFS[:2] else 3)]
    assert len(jobs) == (624 if stage == "controls" else 468)
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(pool.map(run, jobs))
    df.to_csv(DOC / f"{stage}.csv", index=False)
    print(df.groupby(["panel", "name"])[["finish", "safe"]].sum())
