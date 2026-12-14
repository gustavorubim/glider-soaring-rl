"""Post-study coupling check. Keep declarations fixed across trained pilots."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from cockpit_train import digest
from day_train import METHODS, SEEDS
from day_world import OUT, REPORT, fly, offers, study


def combine(workers):
    decisions = pd.read_csv(REPORT / "decisions.csv")
    d = decisions[
        (decisions.split == "test") & decisions.method.isin(["distance", "selective", "cautious"])
    ]
    needed = {
        (r.seed, int(r.hour), r.distance) for r in d.itertuples() if r.launch and r.hour == 19
    }
    checkpoints = [(a, s) for a in METHODS for s in SEEDS]
    lock = json.loads((REPORT / "test.json").read_text())
    for a, s in checkpoints:
        f = OUT / f"{a}-{s}.zip"
        assert digest(f) == lock[f.relative_to(study.ROOT).as_posix()]
    jobs = [(c, a, s) for c in offers("test") if c[2:] in needed for a, s in checkpoints]
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        late = pd.DataFrame(pool.map(fly, jobs))
    late.to_csv(REPORT / "late.csv", index=False)
    controls = pd.read_csv(REPORT / "controls.csv")
    base = controls.query("split=='test' and arm=='auto'")
    scores = pd.concat([pd.read_csv(REPORT / "test.csv"), late, base], ignore_index=True)
    keys = ["seed", "hour", "distance"]
    assert scores.groupby(keys).fingerprint.nunique().eq(1).all()
    rows = []
    for (a, s), g in scores.groupby(["arm", "train_seed"]):
        for method, offered in d.groupby("method"):
            declared = offered[offered.launch == 1]
            chosen = declared[keys].merge(g, on=keys, validate="one_to_one")
            assert len(chosen) == len(declared)
            rows.append(
                dict(
                    arm=a,
                    train_seed=s,
                    method=method,
                    offers=len(offered),
                    launched=len(chosen),
                    finish=chosen.finish.sum(),
                    reserve=chosen.safe.sum(),
                    floor=(chosen.outcome == "landed_out").sum(),
                    timeout=(chosen.outcome == "timeout").sum(),
                    credit=(chosen.finish * chosen.distance).sum() / len(offered),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "coupled.csv", index=False)
    print(
        df[df.method == "selective"]
        .groupby("arm")[["finish", "reserve", "floor", "timeout", "credit"]]
        .mean()
        .round(2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    combine(parser.parse_args().workers)
