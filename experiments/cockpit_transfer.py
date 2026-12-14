"""Exploratory full flights in the opt-in atmosphere, separate from promotion."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from cockpit_eval import freeze, policy
from cockpit_train import REPORT, CockpitPanel, digest, study
from pilot_panel import PilotPanel
from realism_flights import ARCHIVE, background
from realism_flights import REPORT as CALIBRATION

from soaring_rl.envs.realism import RealisticSoaringEnv


@torch.inference_mode()
def run(job):
    day, bg, seed, arm, rep = job
    env = RealisticSoaringEnv(
        background=bg,
        task_distance_km=25.0,
        thermal_density=0.3,
        max_time=10800,
        energy_exchange=True,
    )
    panel = PilotPanel(env, groups=()) if arm == "baseline" else CockpitPanel(env, arm)
    plane = study.AuditedFlight(panel, zero_reward=True)
    model = policy(arm, rep)
    try:
        obs, _ = plane.reset(seed=seed)
        frames = np.zeros((1, 8 * len(obs)), np.float32)
        while True:
            frames[:, : -len(obs)] = frames[:, len(obs) :].copy()
            frames[:, -len(obs) :] = obs
            cmd = model.predict(frames, deterministic=True)[0][0]
            obs, _, terminal, truncated, info = plane.step(cmd)
            if terminal or truncated:
                break
        r = info["audit"]
        assert r["energy_error"] < 1e-6
        return dict(
            day=day, seed=seed, arm=arm, train_seed=rep, finish=int(r["outcome"] == "finished"), **r
        )
    finally:
        plane.close()


def plans():
    pick = json.loads((REPORT / "selection.json").read_text())
    assert all(pick[k] == v for k, v in freeze().items())
    cfg = json.loads((CALIBRATION / "frozen.json").read_text())
    assert cfg["weather"] == digest(ARCHIVE / "launch.csv")
    assert cfg["simulator"] == digest(study.ROOT / "soaring_rl/envs/realism.py")
    wx = pd.read_csv(ARCHIVE / "launch.csv")
    wx = wx[(wx.split == "test") & wx.utc.str.endswith("T18:00:00Z")].sort_values("utc")
    assert len(wx) == 2
    wx.to_csv(REPORT / "transfer-backgrounds.csv", index=False)
    seeds = dict(baseline=0, **pick["representatives"])
    for i, row in enumerate(wx.itertuples()):
        bg = replace(background(row), strength_scale=cfg["scale"])
        for j in range(12):
            for arm in ("baseline", "m0", "m2", "thermal", "visual"):
                yield row.utc, bg, 183110000 + 100 * i + j, arm, seeds[arm]


def main(workers):
    jobs = list(plans())
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        rows = []
        for f in as_completed([pool.submit(run, job) for job in jobs]):
            rows.append(f.result())
            if len(rows) % 30 == 0:
                print("atmosphere", len(rows), flush=True)
    df = pd.DataFrame(rows).sort_values(["day", "seed", "arm"])
    assert len(df) == 120 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / "transfer.csv", index=False)
    results = df.groupby(["day", "arm"]).agg(
        finishes=("finish", "sum"),
        reserve=("safe", "sum"),
        cost=("score_time", "mean"),
        low_s=("low_s", "mean"),
        progress=("progress", "mean"),
        landouts=("outcome", lambda x: (x == "landed_out").sum()),
        timeouts=("outcome", lambda x: (x == "timeout").sum()),
    )
    results.to_csv(REPORT / "transfer-summary.csv")
    print(results.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
