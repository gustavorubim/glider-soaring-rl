"""Replay or retrain from the archived weather and packages in a fresh isolated directory."""

import argparse
import os
import shutil
import subprocess
import sys

from season_repeat import ROOT, prepare


def repeat(name, workers, preview):
    folder = prepare(name)
    for f in (
        "soaring_rl/envs/data/tampa-winds-2026.json",
        "docs/season/calibration.json",
        "docs/stride/protocol.md",
        *(
            f"docs/venture/{n}"
            for n in (
                "training.json",
                "inventory.json",
                "forecast.npz",
                "verification.npz",
                "cloud.npz",
                "terrain.npz",
                "solar.npz",
                "model.json",
                "schedule.json",
            )
        ),
    ):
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

    if preview:
        for n in ("ref_fit", "new_fit"):
            shutil.copyfile(ROOT / f"docs/stride/{n}.csv", folder / f"docs/stride/{n}.csv")
        run("experiments/stride_plan.py")
        run(
            "-c",
            "from stride_score import jobs,fly,weights,digest,study; study.B.one_thread(); "
            "j=next(jobs('ref_fit')); f=weights(j[-2],0); print(fly(j,f,digest(f))['outcome'])",
        )
    else:
        w = ["--workers", str(workers)]
        run("experiments/stride_train.py", "--rebuild", *w)
        run("experiments/stride_score.py", "ref_fit", "new_fit", *w)
        run("experiments/stride_plan.py")
        run("experiments/stride_score.py", "reference", "candidates", "routes", *w)
        run("experiments/stride_probe.py", *w)
        run("experiments/stride_vario.py", *w)
        run("experiments/stride_report.py")
        run("experiments/stride_visual.py")
    print(folder / "docs/stride")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    repeat(args.name, args.workers, args.preview)
