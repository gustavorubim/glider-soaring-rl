"""Additional paired route-only panel for rare outcome losses after zero observed discordances."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from energy_scores import audit, contrast, save, summarize
from energy_study import OUT, REPORT, protocol, study, worker
from flight_eval import PANELS
from flight_train import digest

BASE = {"changing": 100110000, "shifted": 101110000}
ROOT = OUT / "extension"
FOLDER = REPORT / "extension"


def design():
    m = protocol()
    previous = {
        seed
        for sets in m.pop("sets").values()
        for plan in sets.values()
        for _, seed, _ in plan["starts"]
    }
    m["arms"] = ["hybrid", "route"]
    m["decision"] = (
        "Fixed 102 extra matched starts per panel. Check both endpoints and timing independently."
    )
    m["panels"] = {
        p: dict(levels=PANELS[p][1], starts=study.launches(b, 17, PANELS[p][1]))
        for p, b in BASE.items()
    }
    m["hashes"]["experiments/energy_extension.py"] = digest(Path(__file__))
    seeds = {seed for plan in m["panels"].values() for _, seed, _ in plan["starts"]}
    assert len(seeds) == 204 and not previous & seeds
    return json.loads(json.dumps(m))


def score(m):
    rows = []
    for panel, plan in m["panels"].items():
        for family, seed, n in plan["starts"]:
            baseline = None
            for arm in m["arms"]:
                with np.load(ROOT / f"{seed}-completion-{arm}.npz") as z:
                    if arm == "hybrid":
                        baseline = z["trace"]
                    row = audit(z, arm, baseline)
                    assert (row["seed"], row["arm"], row["family"], row["n_points"]) == (
                        seed,
                        arm,
                        family,
                        n + 2,
                    )
                    rows.append(dict(panel=panel, **row))
    df = pd.DataFrame(rows)
    assert len(df) == 408 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    save(FOLDER, "flights", df)
    summary = summarize(pd.concat([df, df.assign(panel="all")]), ["panel", "arm"])
    save(FOLDER, "summary", summary)
    save(FOLDER, "families", summarize(df, ["panel", "family", "arm"]))
    pairs = [
        contrast(g, label, "route", "hybrid") for label, g in [("all", df), *df.groupby("panel")]
    ]
    save(FOLDER, "paired", pd.DataFrame(pairs))
    print(summary.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    m = design()
    for dest in [ROOT, FOLDER]:
        dest.mkdir(exist_ok=True, parents=True)
        path = dest / "manifest.json"
        if path.exists():
            assert m == json.loads(path.read_text())
        path.write_text(json.dumps(m, indent=2))
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=study.B.one_thread) as pool:
        jobs = [
            pool.submit(
                worker, "extension", panel, (family, seed, n, "completion", arm, ROOT, False)
            )
            for panel, plan in m["panels"].items()
            for family, seed, n in plan["starts"]
            for arm in m["arms"]
            if not (ROOT / f"{seed}-completion-{arm}.npz").exists()
        ]
        for i, f in enumerate(as_completed(jobs), 1):
            f.result()
            if i % 40 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)
    score(m)


if __name__ == "__main__":
    main()
