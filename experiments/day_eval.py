"""Freeze every comparison before starting the first scored flight."""

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from cockpit_train import digest
from day_world import OUT, PACKAGE, REPORT, fly, offers, study


def jobs(stage):
    if stage == "controls":
        for split in ("development", "validation", "test"):
            for c in offers(split):
                yield c, "auto", 0
                if split == "test":
                    yield c, "oracle", 0
                    if c[3] == 18:
                        yield c, "spread", 0
    else:
        from day_train import METHODS, SEEDS

        for c in offers(stage):
            if c[3] == 18:
                for a in METHODS:
                    for s in SEEDS:
                        yield c, a, s


def prepare(stage):
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "controls" and REPORT.parent == OUT:
        REPORT.mkdir(exist_ok=True)
        for name in ("forecast.csv", "afternoon.csv"):
            if not (REPORT / name).exists():
                shutil.copyfile(study.ROOT / "docs/day-study" / name, REPORT / name)


def run(stage, workers):
    prepare(stage)
    cases = list(jobs(stage))
    files = [
        PACKAGE / "model.zip",
        REPORT / "forecast.csv",
        Path(__file__),
        Path(__file__).with_name("day_world.py"),
        study.ROOT / "soaring_rl/envs/realism.py",
    ]
    if stage != "controls":
        files.append(Path(__file__).with_name("day_train.py"))
        for a, s in sorted({(a, s) for _, a, s in cases}):
            p = OUT / f"{a}-{s}.zip"
            assert digest(p) == json.loads(p.with_suffix(".json").read_text())["sha256"]
            files.append(p)
    lock = {str(f.relative_to(study.ROOT).as_posix()): digest(f) for f in files}
    path = REPORT / (stage + ".json")
    if path.exists():
        assert lock == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(lock, indent=2) + "\n")
    t = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        submitted = {pool.submit(fly, j): j for j in cases}
        for f in as_completed(submitted):
            results.append(f.result())
            if len(results) % 50 == 0:
                print(stage, len(results), len(cases), round(time.monotonic() - t), flush=True)
                pd.DataFrame(results).to_csv(OUT / (stage + ".csv"), index=False)
    df = pd.DataFrame(results).sort_values(["seed", "hour", "distance", "arm", "train_seed"])
    std = df[df.arm != "spread"]
    assert std.groupby(["seed", "hour"]).sky.nunique().eq(1).all()
    assert std.groupby(["seed", "condition"]).fingerprint.nunique().eq(1).all()
    df.to_csv(REPORT / (stage + ".csv"), index=False)
    print(df.groupby(["split", "arm"])[["finish", "safe"]].sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["controls", "validation", "test"])
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    run(args.stage, args.workers)
