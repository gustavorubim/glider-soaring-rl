"""Exploratory sensitivity. Force the same 60 km, three-hour offer on every test date."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from cockpit_train import digest, study
from season import REPORT, Plan, table
from season_score import BASE, OFFSETS, freeze, pilot
from season_train import make_view


def controls():
    for i, (day, (_, p, split)) in enumerate(table().items()):
        if split == "test":
            for name in BASE:
                yield "fixed", day, OFFSETS["test"] + i, "accepted" if p else "declined", name, 0


@torch.inference_mode()
def fixed(job, sha):
    _, day, seed, decision, name, s = job
    wx = table()[day][0]
    p = Plan(day, "test", 18, 21, 60, 1 + int(day) % 3, 0)
    model, strategy, arm = pilot(name, s, sha)
    view = make_view(p, wx, seed, "normal", strategy, arm)
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    state = None
    while True:
        if view.env.frame.panel.tick % view.cadence == 0:
            action, state = model.predict(obs, state=state, deterministic=True)
        obs, _, term, trunc, info = audit.step(action)
        if term or trunc:
            break
    audit.close()
    r = info["audit"]
    assert abs(r["km"] - 60) < 1e-6 and r["energy_error"] < 1e-6
    return dict(
        name=name,
        seed=seed,
        day=day,
        decision=decision,
        finish=int(r["outcome"] == "finished"),
        **r,
    )


def run(workers):
    jobs = list(controls())
    hashes = freeze(jobs, "fixed")
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(pool.map(fixed, jobs, [hashes[f"{j[-2]}-0"] for j in jobs]))
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / "fixed.csv", index=False)
    print(
        df.groupby(["name", "decision"]).agg(
            starts=("day", "size"), finish=("finish", "sum"), reserve=("safe", "sum")
        )
    )
    (REPORT / "fixed-source.json").write_text(
        json.dumps({"season_fixed.py": digest(Path(__file__))}) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args().workers)
