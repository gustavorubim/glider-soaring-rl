"""Offline repeat. Rebuild earlier managers if their ignored checkpoints are unavailable."""

import argparse
import os
import shutil
import subprocess
import sys

from season_repeat import ROOT, prepare


def repeat(name, workers, device, preview):
    folder = prepare(name)
    for f in (
        "soaring_rl/envs/data/tampa-winds-2026.json",
        "docs/season/calibration.json",
        "docs/stride/protocol.md",
        "docs/stride/options.csv",
        "docs/altair/protocol.md",
        *(
            f"docs/venture/{n}"
            for n in (
                "training.json",
                "inventory.json",
                "forecast.npz",
                "verification.npz",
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

    w = ["--workers", str(workers)]
    if preview:
        run(
            "-c",
            "import altair_train as a; a.study.B.one_thread(); a.OUT.mkdir(parents=True); "
            f"a.BUDGET=a.ROLLOUT; print(a.train_one('integrated',450000003,'{device}')); "
            "print(a.PPO.load(a.file('integrated',450000003),device='cpu').observation_space)",
        )
    else:
        run("experiments/altair_samples.py", "--workers", str(min(workers, 4)))
        run("experiments/altair_distill.py", "--device", device)
        run("experiments/altair_train.py", "--device", device, *w)
        run("experiments/stride_train.py", "--rebuild", *w)
        run("experiments/stride_score.py", "reference", "candidates", *w)
        run("-c", "from stride_report import manifest; manifest()")
        for s in (381000000, 382000000, 383000000):
            target = folder / f"experiments/results/venture/strategic-{s}-524288.zip"
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(folder / f"experiments/results/stride/strategic-{s}.zip", target)
        run("experiments/altair_score.py", "controls", "direct", "stress", *w)
        run("experiments/altair_report.py")
        run("experiments/altair_visual.py")
        run("experiments/altair_preflight.py", *w)
        run("experiments/altair_planning_report.py")
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    repeat(args.name, args.workers, args.device, args.preview)
