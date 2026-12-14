"""Run the archived forecast experiment in an isolated, write-once copy."""

import argparse
import os
import shutil
import subprocess
import sys

from season_repeat import ROOT, prepare


def repeat(name, workers, preview):
    folder = prepare(name)
    for f in [
        "soaring_rl/envs/data/tampa-winds-2026.json",
        "docs/season/calibration.json",
        "docs/horizon/protocol.md",
        "docs/horizon/forecast.npz",
        "docs/horizon/verification.npz",
        "docs/horizon/inventory.json",
    ]:
        (folder / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, folder / f)
    env = os.environ.copy()
    env.pop("SOARING_DAY_RUN", None)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, [folder, folder / "experiments"])),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=folder, env=env, check=True)

    w = ["--workers", str(workers)]
    if preview:
        # Exercise actual reset, audit and pilot loading before using the archived development table.
        run(
            "-c",
            "from horizon_score import jobs, fly, checkpoint, study, digest; study.B.one_thread(); j=next(jobs('train')); print(fly(j,digest(checkpoint(*j[-2:])))['outcome'])",
        )
        shutil.copyfile(ROOT / "docs/horizon/train.csv", folder / "docs/horizon/train.csv")
    else:
        run("experiments/horizon_train.py", *w)
        run("experiments/horizon_score.py", "train", *w)
    run("experiments/horizon_plan.py")
    run("experiments/horizon_map.py")
    if not preview:
        run(
            "experiments/horizon_score.py",
            "validation",
            "confirm",
            "test",
            "deterioration",
            "plans",
            "legacy",
            *w,
        )
        run("experiments/horizon_report.py")
        run("experiments/horizon_visual.py")
    print(folder / "docs/horizon")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    repeat(args.name, args.workers, args.preview)
