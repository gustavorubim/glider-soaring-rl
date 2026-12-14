"""Exploratory replication on fresh launches after inspecting the main study."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from flight_eval import PANELS
from reserve_eval import freeze, launches, worker
from reserve_report import compare, summarize
from reserve_train import OUT, REPORT, SEEDS, digest, study


def cases():
    return [
        (panel, family, levels[family], seed, n)
        for i, (panel, (_, levels)) in enumerate(PANELS.items())
        for family, seed, n in study.launches(157110000 + i * 1000000, 10, levels)
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    pick = json.loads((REPORT / "selection.json").read_text())
    assert pick == {**pick, **freeze()}
    stage = "followup"
    folder = OUT / stage
    folder.mkdir(exist_ok=True)
    token = dict(code=digest(Path(__file__)), selection=digest(REPORT / "selection.json"))
    stamp = folder / "lock"
    if stamp.exists() and json.loads(stamp.read_text()) != token:
        raise ValueError("Changed follow-up study")
    stamp.write_text(json.dumps(token))
    work = cases()
    assert len(set(c[3] for c in work)) == len(work) == 120
    assert set(c[3] for c in work).isdisjoint(
        c[3] for stage_name in ("validation", "test") for c in launches(stage_name)
    )
    agents = [("baseline", 0), *[("joint", s) for s in SEEDS]]
    jobs = [(stage, a, s, c) for c in work for a, s in agents]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        for f in as_completed([pool.submit(worker, k) for k in jobs]):
            rows.append(f.result())
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    df = pd.DataFrame(rows).sort_values(["panel", "seed", "arm", "train_seed"])
    assert len(df) == 480 and not df.duplicated(["seed", "arm", "train_seed"]).any()
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert df.energy_error.lt(1e-6).all() and df.circled.eq(df.circle_s).all()
    df.to_csv(REPORT / "followup.csv", index=False)
    summarize(df, ["arm", "train_seed"]).to_csv(REPORT / "followup-seeds.csv", index=False)
    summarize(df, ["panel", "arm"]).to_csv(REPORT / "followup-panels.csv", index=False)
    summarize(df, ["arm"]).to_csv(REPORT / "followup-overall.csv", index=False)
    pairs = [
        r
        for panel, g in [("all", df), *df.groupby("panel")]
        for r in compare(g, panel, arms=("joint",))
    ]
    pd.DataFrame(pairs).to_csv(REPORT / "followup-pairs.csv", index=False)
    print(df.groupby(["arm", "train_seed"])[["finish", "safe"]].sum())


if __name__ == "__main__":
    main()
