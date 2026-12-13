"""Run the 32 declared sparse discovery flights, independently of official ranking seeds."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO

# The occupied blocks were specified before collecting the sparse demonstrations.
# Both start far beyond the ordinary development and sealed test namespaces.
BLOCKS = (85_000_000, 85_100_000)
FAMILIES = (
    ("test:dens_1@reference", "test:dens_1", "reference", 3_308_000),
    ("night:sparse@changing", "night:sparse", "changing", 3_301_000),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    eng = a.engine.resolve()
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=eng, text=True).strip()
        != "e7b5f05f1540f5f93228e0f9724f069415c57939"
    ):
        raise ValueError("sparse discovery requires the registered reference scoring engine")
    sys.path[:0] = [str(eng / "experiments"), str(eng)]
    from overnight.bench import replay

    torch.set_num_threads(1)
    model = PPO.load(a.model, device="cpu")
    config = json.loads(a.config.read_text())
    rows = []
    for block in BLOCKS:
        for label, level, sky, start in FAMILIES:
            seeds = [start + block + i for i in range(8)]
            result = replay(model, config, (label, level, sky, seeds), "route", True)
            if [(r["condition"], r["seed"]) for r in result] != [(label, s) for s in seeds]:
                raise ValueError("incomplete sparse discovery replay")
            rows.extend(result)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temp = a.out.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(a.out)
    receipt = dict(
        model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
        episodes=len(rows),
        result_sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(),
    )
    receipt_path = a.out.with_suffix(".json")
    temp = receipt_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    temp.replace(receipt_path)


if __name__ == "__main__":
    main()
