"""Make an isolated local study with the archived inputs. Never replace published scores."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(name):
    if not name.isalnum():
        raise ValueError("Use an alphanumeric study name")
    folder = ROOT / "experiments/results/season-repeats" / name
    folder.mkdir(parents=True, exist_ok=False)
    for source in ("experiments", "soaring_rl"):
        for base, dirs, files in os.walk(ROOT / source):
            dirs[:] = [d for d in dirs if d not in ("results", "__pycache__")]
            for filename in files:
                if filename.endswith(".py"):
                    f = Path(base) / filename
                    target = folder / f.relative_to(ROOT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, target)
    for pilot in ("autonomous_pilot", "cockpit_pilot"):
        shutil.copytree(ROOT / "models" / pilot, folder / "models" / pilot)
    for name in (
        "day-study/forecast.csv",
        "day-study/afternoon.csv",
        "realism/observed.csv",
        "season/protocol.md",
        "season/weather.csv",
        "season/training-weather.csv",
        "season/inventory.json",
    ):
        target = folder / "docs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "docs" / name, target)
    return folder


def repeat(folder, workers, preview):
    env = os.environ.copy()
    env.pop("SOARING_DAY_RUN", None)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, [folder, folder / "experiments"])),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def call(module, *args):
        subprocess.run(
            [sys.executable, f"experiments/season{module}.py", *args],
            cwd=folder,
            env=env,
            check=True,
        )

    call("", "freeze")
    if not preview:
        w = ["--workers", str(workers)]
        call("", "calibrate", *w)
        call("_train", "train", *w)
        call(
            "_score",
            "probability",
            "validation",
            "confirm",
            "test",
            "challenge",
            "stress",
            "regression",
            "options",
            *w,
        )
        call("_fixed", *w)
        call("_report")
        call("_visual")
    print(folder / "docs/season")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--preview", action="store_true", help="Only regenerate task offers")
    args = parser.parse_args()
    repeat(prepare(args.name), args.workers, args.preview)
