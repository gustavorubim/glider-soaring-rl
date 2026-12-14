"""Exploratory paired restarts from the independent probe decisions."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from fork_eval import MODELS, freeze, policy
from fork_flights import (
    HORIZONS,
    OUT,
    PARENT,
    REPORT,
    advance,
    courses,
    make_vec,
    point,
    study,
    utility,
)
from thermal_eval import circle_runs


@torch.inference_mode()
def restart(item):
    case, tick, fp = item
    panel, family, level, seed, _ = case
    vec = make_vec(PARENT["settings"], level, panel)
    rows = []
    try:
        env = vec.venv.venv.envs[0]
        vec.seed(seed)
        obs = vec.reset()
        assert env.fp == fp
        parent = policy("baseline", 0)
        for _ in range(tick):
            done, _ = advance(env, obs, parent.predict(obs, deterministic=True)[0][0])
            assert not done
        assert env.env.frame.panel.tick == tick
        with np.load(OUT / "probe" / f"trace-{seed}.npz") as z:
            expected = z["normal"]
        with np.load(OUT / "probe" / f"{seed}.npz") as z:
            np.testing.assert_array_equal(obs[0], z["obs"][0, 0, 0])
        for arm, s in MODELS:
            clone, x = copy.deepcopy((env, obs))
            actor = policy(arm, s)
            trace = [point(clone)]
            yaw = [0.0]
            outcome = "flying"
            for _ in range(max(HORIZONS)):
                done, info = advance(clone, x, actor.predict(x, deterministic=True)[0][0])
                trace.append(point(clone))
                yaw.append(clone.unwrapped.state.yaw_rate)
                if done:
                    outcome = info["audit"]["outcome"]
                    break
            z = np.array(trace)
            if arm == "baseline":
                np.testing.assert_array_equal(z, expected[: len(z)])
            for h in HORIZONS:
                segment = z[: h + 1]
                status = outcome if len(segment) == len(z) else "flying"
                log = np.column_stack([segment[:, :5], yaw[: h + 1]])
                rows.append(
                    dict(
                        arm=arm,
                        train_seed=s,
                        seed=seed,
                        panel=panel,
                        condition=family,
                        tick=tick,
                        start_m=z[0, 2],
                        horizon=h,
                        elapsed=len(segment) - 1,
                        outcome=status,
                        progress_km=(z[0, 5] - segment[-1, 5]) / 1000,
                        height_change_m=segment[-1, 2] - z[0, 2],
                        minimum_m=segment[:, 2].min(),
                        below_300=int(segment[:, 2].min() < 300),
                        circle_s=sum(b - a for a, b in circle_runs(log)),
                        value=utility(segment, status, h),
                    )
                )
        return rows
    finally:
        vec.close()


def main(workers):
    probe = pd.read_csv(REPORT / "probe.csv").query('option=="normal"').set_index("seed")
    jobs = [
        (c, int(probe.loc[c[3], "tick"]), probe.loc[c[3], "fingerprint"])
        for c in courses("probe")
        if c[3] in probe.index
    ]
    lock = freeze()
    assert lock == {k: json.loads((REPORT / "selection.json").read_text())[k] for k in lock}
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        df = pd.DataFrame([r for batch in pool.map(restart, jobs) for r in batch])
    assert len(df) == len(probe) * len(MODELS) * len(HORIZONS)
    df.to_csv(REPORT / "transfer.csv", index=False)
    summary = df.groupby(["horizon", "arm"])[
        ["progress_km", "height_change_m", "circle_s", "below_300", "value"]
    ].mean()
    summary.to_csv(REPORT / "transfer-summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
