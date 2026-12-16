"""Retrain Cockpit and Strategic with the reward they used by accident and the corrected one.

Same budget, skies and seeds for both rewards. Scored on the 82 fixed 60 km regional cases.
"""

import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/reward-rerun"
DOC = ROOT / "docs/roadmap-data"
SEEDS = [472000000 + 1000000 * k for k in range(5)]
PILOTS = {"cockpit": "balanced", "strategic": "manager"}
REWARDS = ("glide20", "surplus34")


def fit(job):
    import torch

    torch.set_num_threads(1)
    from day_train import BUDGET, Practice, train
    from season_train import SeasonalPractice

    from soaring_rl.envs.rewards import require_reward, set_reward

    pilot, reward, seed = job
    base = Practice if pilot == "cockpit" else SeasonalPractice

    class Rewarded(base):
        def reset(self, **kw):
            out = super().reset(**kw)
            # The shaping keeps the previous potential, so restart it under the chosen reward.
            e = set_reward(self.plane, reward).unwrapped
            require_reward(e)
            e._prev_potential = e._potential(e.task.distance_to_go(e.state.x, e.state.y))
            return out

    folder = OUT / f"{pilot}-{reward}"
    folder.mkdir(parents=True, exist_ok=True)
    arm = PILOTS[pilot]
    if not (folder / f"{arm}-{seed}.json").exists():
        train((arm, seed), strategy="residual", budget=BUDGET, folder=folder, factory=Rewarded)
    return job


def score(job):
    import torch

    torch.set_num_threads(1)
    from altair_train import regional
    from day_train import FlightView, load_policy

    (pilot, reward, seed), day, case = job
    arm = PILOTS[pilot]
    model = load_policy(arm, OUT / f"{pilot}-{reward}" / f"{arm}-{seed}.zip")
    env, ctx = regional(day, case, 60, "normal")
    view = FlightView(env, "residual", arm, ctx)
    obs, _ = view.reset(seed=case)
    low = 1e9
    while True:
        if env.step_count % view.cadence == 0:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = view.step(action)
        low = min(low, env.state.alt)
        if term or trunc:
            break
    return pilot, reward, seed, day, case, int(env.task.finished), low, env.time


if __name__ == "__main__":
    fits = [(p, r, s) for s in SEEDS for p in PILOTS for r in REWARDS]
    if len(sys.argv) > 1:
        fits = fits[: int(sys.argv[1])]
    with ProcessPoolExecutor(20) as pool:
        for j in pool.map(fit, fits):
            print("trained", *j, flush=True)
        from stride_score import jobs as original_jobs

        pairs = sorted({(str(j[1]), int(j[2])) for j in original_jobs("reference") if j[0] == "primary" and j[4] == 60})
        print(len(pairs), "cases", zlib.crc32(json.dumps(pairs).encode()), flush=True)
        rows = pool.map(score, [(f, d, c) for f in fits for d, c in pairs], chunksize=4)
        d = pd.DataFrame(rows, columns="pilot reward seed day case finish low seconds".split())
    d["reserve"] = d.finish * (d.low >= 300)
    DOC.mkdir(exist_ok=True)
    d.round(1).to_csv(DOC / "reward-rerun.csv", index=False)
    g = d.groupby(["pilot", "reward", "seed"])[["finish", "reserve"]].sum()
    print(g.unstack("seed"))
    print(d.groupby(["pilot", "reward"])[["finish", "reserve"]].agg(["sum", "count"]))
