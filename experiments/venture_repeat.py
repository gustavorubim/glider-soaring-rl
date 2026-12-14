"""Reproduce the study offline without overwriting published results."""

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
        "docs/horizon/model.json",
        "docs/horizon/train.csv",
        "docs/venture/protocol.md",
        "docs/venture/inventory.json",
        *(
            f"docs/venture/{k}.npz"
            for k in ("forecast", "verification", "solar", "terrain", "cloud")
        ),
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

    run("experiments/venture_plan.py")
    run("experiments/venture_map.py")
    if preview:
        run(
            "-c",
            "from venture_score import OUT, jobs, fly, model_file, study, digest; "
            "study.B.one_thread(); (OUT/'traces').mkdir(parents=True); "
            "j=next(jobs('baselines')); print(fly(j,digest(model_file(*j[-3:])))['outcome'])",
        )
    else:
        w = ["--workers", str(workers)]
        run("experiments/venture_train.py", *w)
        run(
            "experiments/venture_score.py",
            "baselines",
            "alternatives",
            "fading_refs",
            "validation",
            "confirm",
            "primary",
            "fading",
            "legacy",
            *w,
        )
        run("experiments/venture_report.py")
        run("experiments/venture_visual.py")
    print(folder / "docs/venture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    repeat(args.name, args.workers, args.preview)
