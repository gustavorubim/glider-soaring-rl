"""Test fixed-budget training continuations under the energy-exchanging aircraft response."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
from stable_baselines3 import PPO

ENGINE = "1aeb6841d63dd4d24e444ed1dd361d3e5a45d6c2"
FRESH_SHIFT = 86_000_000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    engine = a.engine.resolve()
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip()
        != ENGINE
    ):
        raise ValueError("wrong energy-response evaluation engine")
    sys.path[:0] = [str(engine / "experiments"), str(engine)]
    from overnight.bench import replay
    from overnight.panels import cases

    groups = defaultdict(list)
    for label, level, sky, seed in cases("rank"):
        if sky == "reference":
            groups[label, level, sky].append(seed)
    torch.set_num_threads(1)
    model = PPO.load(a.model, device="cpu")
    cfg = json.loads(a.config.read_text())
    rows = []
    for cohort, shift in (("original", 0), ("fresh", FRESH_SHIFT)):
        for group, base in groups.items():
            seeds = [s + shift for s in base]
            flights = replay(model, cfg, (*group, seeds), "route", True, energy_exchange=True)
            if [x["seed"] for x in flights] != seeds or any(
                x["changing"] or x["energy_error"] is None or x["energy_error"] > 1e-6
                for x in flights
            ):
                raise ValueError("incomplete or physically inconsistent aircraft response replay")
            rows.extend(dict(cohort=cohort, **x) for x in flights)
    if len({(x["condition"], x["seed"]) for x in rows}) != 64:
        raise ValueError("expected 64 distinct physical starts")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temp = a.out.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(a.out)
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("model_sha256", a.model),
            ("config_sha256", a.config),
            ("result_sha256", a.out),
        )
    }
    meta = a.out.with_suffix(".json")
    temp = meta.with_suffix(".json.tmp")
    temp.write_text(json.dumps(dict(engine=ENGINE, flights=len(rows), **hashes), indent=2) + "\n")
    temp.replace(meta)


if __name__ == "__main__":
    main()
