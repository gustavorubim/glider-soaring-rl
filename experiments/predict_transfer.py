"""Independent launches under two historical forecast backgrounds. No selection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from cockpit_train import CockpitPanel, digest, study
from pilot_panel import PilotPanel
from predict_data import REPORT
from predict_eval import action, freeze, pilot
from realism_flights import background
from thermal_eval import selection

from soaring_rl.envs.realism import RealisticSoaringEnv


@torch.inference_mode()
def run(job):
    day, bg, seed, arm, s = job
    env = RealisticSoaringEnv(
        background=bg,
        task_distance_km=25.0,
        thermal_density=0.3,
        max_time=10800,
        energy_exchange=True,
    )
    panel = PilotPanel(env, groups=()) if arm == "baseline" else CockpitPanel(env, "visual")
    model = pilot(arm, s)
    plane = study.AuditedFlight(panel, zero_reward=True)
    try:
        obs, _ = plane.reset(seed=seed)
        x = np.zeros((1, 8 * len(obs)), np.float32)
        while True:
            x[:, : -len(obs)] = x[:, len(obs) :].copy()
            x[:, -len(obs) :] = obs
            u = action(model, x, panel.frame.panel.tick % 1024 == 0)
            obs, _, term, trunc, info = plane.step(u[0])
            if term or trunc:
                break
        r = info["audit"]
        assert r["energy_error"] < 1e-6
        return dict(
            day=day, seed=seed, arm=arm, train_seed=s, finish=int(r["outcome"] == "finished"), **r
        )
    finally:
        plane.close()


def jobs():
    pick = json.loads((REPORT / "selection.json").read_text())
    assert pick == {**freeze(), **selection(pd.read_csv(REPORT / "validation.csv"))}
    cfg = json.loads((REPORT.parent / "realism/frozen.json").read_text())
    assert cfg["simulator"] == digest(study.ROOT / "soaring_rl/envs/realism.py")
    wx = pd.read_csv(REPORT.parent / "cockpit-study/transfer-backgrounds.csv")
    assert len(wx) == 2 and wx.split.eq("test").all()
    for i, row in enumerate(wx.itertuples()):
        bg = replace(background(row), strength_scale=cfg["scale"])
        for j in range(12):
            for arm, s in dict(baseline=0, **pick["representatives"]).items():
                yield row.utc, bg, 202110000 + 100 * i + j, arm, s


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cases = list(jobs())
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame(list(pool.map(run, cases)))
    assert len(df) == 120 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / "transfer.csv", index=False)
    print(df.groupby(["day", "arm"])[["finish", "safe"]].sum())
