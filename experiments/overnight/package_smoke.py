"""Verify the actual downloadable archives with the normal evaluation CLI after qualification."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, read_rows, save  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    r = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    while not all(
        (r / f).is_file() for f in ("joint-handoff.ready.json", "speed-handoff.ready.json")
    ):
        if not args.wait:
            raise ValueError("both final model packages must be ready")
        if (r / "STOP").exists():
            return
        time.sleep(20)
    primary = json.loads((r / "locked.json").read_text())["candidate"]
    speed = json.loads((r / "speed-nomination.json").read_text())["candidate"]
    cap = json.loads((r / "state.json").read_text())["registry"]["cap"]
    report = {}
    for label, c in (
        ("cloud_map_agent_cap", cap),
        ("overnight_general_candidate", primary),
        ("overnight_speed_candidate", speed),
    ):
        package = EXP.parent / "models" / label
        model = package / "model.zip"
        cfg = package / "config.json"
        if digest(model) != c["sha256"]:
            raise ValueError("packaged archive differs from its original identity")
        dest = r / "packaged-demo" / label
        subprocess.run(
            [
                sys.executable,
                str(EXP / "eval_model.py"),
                "--model",
                str(model),
                "--config",
                str(cfg),
                "--speed-guidance",
                "route",
                "--level",
                "test:boss",
                "--eval-episodes",
                "3",
                "--eval-seed-base",
                "91000000",
                "--out",
                str(dest),
            ],
            cwd=EXP.parent,
            check=True,
        )
        rows = read_rows(dest / "episodes.csv")
        if [int(x["eval_seed"]) for x in rows] != list(range(91000000, 91000003)) or any(
            x["outcome"] not in ("finished", "landed_out", "timeout") for x in rows
        ):
            raise ValueError("incomplete deployment smoke test")
        report[label] = dict(
            archive_sha256=digest(model),
            deployment_config_sha256=digest(cfg),
            episodes=[
                dict(
                    seed=int(x["eval_seed"]),
                    outcome=x["outcome"],
                    seconds=float(x["flight_time_s"]),
                )
                for x in rows
            ],
        )
    save(out / "packaged-demo.json", report)
    save(r / "packaged-demo.ready.json", dict(packages=len(report), flights=3 * len(report)))


if __name__ == "__main__":
    main()
