"""Fly the packaged pilots with and without the simulated cloud map, on identical starts."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "docs/roadmap-data/cloud-map.csv"
SEED = 471000000
N = 60


def fly(job):
    agent, level, seed, blind = job
    import eval_model
    import numpy as np
    import pilot_panel
    import run
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    # Workers are reused, so restore the real map for every flight that should see it.
    if not hasattr(pilot_panel, "real_map"):
        pilot_panel.real_map = pilot_panel.cloud_map
    pilot_panel.cloud_map = (
        (lambda *a, **k: np.zeros(49, np.float32)) if blind else pilot_panel.real_map
    )
    sys.argv = ["eval_model.py", "--agent", agent, "--level", level, "--eval-episodes", "1"]
    sys.argv += ["--eval-seed-base", str(seed), "--out", "unused"]
    a = eval_model.parse_args()
    ns = eval_model.evaluation_args(a)
    if agent == "cockpit":
        from day_train import load_cockpit

        model = load_cockpit()
    else:
        model = PPO.load(a.model, device="cpu")
    r = run.evaluate(model, ns, None, False)[0][0]
    keep = (r["success"], round(r["progress"], 3), r["climb_circling_s"], r["timeout"])
    return agent, level, blind, seed, *keep


if __name__ == "__main__":
    jobs = [
        (agent, level, SEED + i, blind)
        for agent in ("autonomous", "cockpit")
        for level in ("test:boss", "night:ordinary")
        for i in range(N)
        for blind in (0, 1)
    ]
    cols = "agent level blind seed finish progress climb_s timeout".split()
    with ProcessPoolExecutor(10) as pool:
        d = pd.DataFrame(pool.map(fly, jobs), columns=cols)
    d.to_csv(OUT, index=False)
    print(d.groupby(["agent", "level", "blind"])[["finish", "progress", "climb_s"]].mean())
