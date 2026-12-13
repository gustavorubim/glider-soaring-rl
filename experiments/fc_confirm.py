"""Evaluate the predeclared median pilot for each finalist. No confirmation tuning."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
import roll_study as study
from fc_eval import PANELS, SPEED, run, worker
from fc_train import REPORT, SEEDS, train


def select(df):
    scores = df.groupby("variant").score_time.mean().drop("clean")
    groups = scores.groupby(scores.index.str.split("-").str[-1]).mean().sort_values()
    print(groups, flush=True)
    return groups.drop("base").index[0]


def advance(df):
    valid = []
    for key in SPEED:
        for _, p in df.groupby("panel"):
            a = p[p.variant == key].set_index("seed")
            b = p[p.variant == "clean"].set_index("seed")
            shared = (a.finish * b.finish).astype(bool)
            if (
                a.finish.sum() < b.finish.sum()
                or a.safe.sum() < b.safe.sum()
                or not ((a.seconds / b.seconds)[shared].mean() < 1)
            ):
                break
        else:
            valid.append(key)
    return (
        df[df.variant.isin(valid)].groupby("variant").score_time.mean().nsmallest(1).index.tolist()
    )


if __name__ == "__main__":
    df = pd.read_csv(REPORT / "screen.csv")
    winner = select(df)
    jobs = list(product(SEEDS[3:], ["base", winner]))
    print("Extra training", jobs, flush=True)
    with ProcessPoolExecutor(max_workers=4, initializer=study.B.one_thread) as pool:
        extra = list(pool.map(train, jobs))
        history = json.loads((REPORT / "training.json").read_text())
        (REPORT / "training.json").write_text(
            json.dumps([r for r in history if r["seed"] in SEEDS[:3]] + extra, indent=2) + "\n"
        )
        futures = [
            pool.submit(worker, "screen", panel, case, f"{s}-{group}")
            for i, panel in enumerate(PANELS)
            for case in study.launches(110110000 + i * 1000000, 1, PANELS[panel][1])
            for s, group in jobs
        ]
        added = pd.DataFrame([f.result() for f in futures])
    added.to_csv(REPORT / "extra.csv", index=False, float_format="%.9g")
    merged = pd.concat([df, added], ignore_index=True)
    assert merged.groupby("seed").fingerprint.nunique().max() == 1
    scores = merged.groupby("variant").score_time.mean()
    finalists = []
    for group in ("base", winner):
        rank = scores.loc[[f"{seed}-{group}" for seed in SEEDS]].sort_values()
        finalists.append(rank.index[2])
    finalists += advance(pd.read_csv(REPORT / "hardware.csv"))
    print("Confirming", finalists, flush=True)
    (REPORT / "selection.json").write_text(json.dumps(finalists) + "\n")
    run("confirm", finalists, 18)
