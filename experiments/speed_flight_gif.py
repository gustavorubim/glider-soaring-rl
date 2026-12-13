"""Render and verify one matched benchmark flight for the speed/reserve study."""

import argparse
import csv
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

from speed_study import policy_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--reference", default="incumbent")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title")
    a = parser.parse_args()
    here = Path(__file__).resolve().parent
    work = a.study / "media" / a.out.stem
    paths = []
    rows = []
    for name in (a.reference, a.policy):
        folder = work / name
        model, cfg, mode = policy_files(name, a.study)
        cmd = [
            sys.executable,
            str(here / "eval_model.py"),
            "--model",
            str(model),
            "--config",
            str(cfg),
            "--speed-guidance",
            mode,
            "--level",
            "test:" + a.bucket,
            "--eval-episodes",
            "1",
            "--eval-seed-base",
            str(a.seed),
            "--trajectories",
            "--out",
            str(folder),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        data_name = ("route_" if name == "route" else "") + a.split + ".csv"
        with (a.study / data_name).open() as f:
            expected = next(
                r
                for r in csv.DictReader(f)
                if r["policy"] == name and r["bucket"] == a.bucket and int(r["seed"]) == a.seed
            )
        path = folder / "trajectories.pkl"
        with path.open("rb") as f:
            (episode,) = pickle.load(f)
        result = episode["result"]
        if (
            result["flight_time_s"] != float(expected["seconds"])
            or abs(result["progress"] - float(expected["progress"])) > 0.00012
        ):
            raise ValueError(f"Trace does not reproduce scored flight for {name}, seed {a.seed}")
        result.update(
            success=int(expected["outcome"] == "finished"),
            crash=int(expected["outcome"] == "landed_out"),
            circle_s=float(expected["circle_s"]),
            min_agl=float(expected["min_agl"]),
        )
        with path.open("wb") as f:
            pickle.dump([episode], f)
        rows.append(expected)
        paths.append(path)
    title = (
        a.title or f"{a.bucket}  |  {float(rows[0]['task_km']):.0f} km  |  matched flight {a.seed}"
    )
    seconds = max(float(r["seconds"]) for r in rows)
    label = {
        "final": "PPO + final glide",
        "cruise": "PPO + direct cruise",
        "route": "PPO + route glide",
    }.get(a.policy, "Speed candidate")
    raw = work / "raw.gif"
    subprocess.run(
        [
            sys.executable,
            str(here / "gif.py"),
            "--a",
            str(paths[0]),
            "--b",
            str(paths[1]),
            "--labels",
            {"incumbent": "Incumbent PPO", "final": "PPO + final glide"}.get(
                a.reference, a.reference
            ),
            label,
            "--seed",
            str(a.seed),
            "--level",
            "test:" + a.bucket,
            "--speed",
            str(math.ceil(seconds / 100)),
            "--fps",
            "8",
            "--bg-every",
            "5",
            "--reserve-agl",
            "300",
            "--title",
            title,
            "--out",
            str(raw),
        ],
        check=True,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw),
            "-vf",
            "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            str(a.out),
        ],
        check=True,
    )
    (work / "paired.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
