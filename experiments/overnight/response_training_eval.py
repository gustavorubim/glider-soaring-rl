"""Test fixed-budget training continuations under the energy-exchanging aircraft response."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from stable_baselines3 import PPO

ENGINE = "1aeb6841d63dd4d24e444ed1dd361d3e5a45d6c2"
FRESH_SHIFT = 86_000_000
LOCKED_SHIFT = 900_000_000


def locked_responses(root, model, config):
    if not (root / "locked.json").is_file():
        raise ValueError("final aircraft-response flights require a frozen candidate")
    lock = json.loads((root / "locked.json").read_text())
    state = json.loads((root / "state.json").read_text())
    if state.get("locked") != lock:
        raise ValueError("state and checkpoint lock disagree")
    fast = json.loads((root / "speed-nomination.json").read_text())["candidate"]
    choices = (lock["candidate"], fast, state["registry"]["cap"], state["registry"]["warm"])
    identity = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (model, config))
    if not any(identity == (c["sha256"], c["config_sha256"]) for c in choices):
        raise ValueError("weights and config must match a frozen nominee or reference")
    return (("reference", LOCKED_SHIFT, False), ("energy_exchange", LOCKED_SHIFT, True))


def check_flights(flights, seeds, coupled):
    if [row["seed"] for row in flights] != seeds:
        raise ValueError("incomplete aircraft response replay")
    for row in flights:
        residual = row["energy_error"]
        valid_energy = (
            residual is not None and 0.0 <= residual <= 1e-6 if coupled else residual is None
        )
        if row["changing"] or not valid_energy:
            raise ValueError("physically inconsistent aircraft response replay")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--locked-root", type=Path, help="run the reserved post-lock aircraft twins")
    a = p.parse_args()
    arms = (("original", 0, True), ("fresh", FRESH_SHIFT, True))
    if a.locked_root:
        arms = locked_responses(a.locked_root.resolve(), a.model, a.config)
    started = datetime.now(timezone.utc).isoformat()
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
    for cohort, shift, coupled in arms:
        for group, base in groups.items():
            seeds = [s + shift for s in base]
            flights = replay(model, cfg, (*group, seeds), "route", True, energy_exchange=coupled)
            check_flights(flights, seeds, coupled)
            rows.extend(dict(cohort=cohort, **x) for x in flights)
    if len(rows) != 64 or len({(x["cohort"], x["condition"], x["seed"]) for x in rows}) != 64:
        raise ValueError("expected 64 distinct arm and launch pairs")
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
    temp.write_text(
        json.dumps(
            dict(
                engine=ENGINE,
                started_utc=started,
                flights=len(rows),
                locked=bool(a.locked_root),
                **hashes,
            ),
            indent=2,
        )
        + "\n"
    )
    temp.replace(meta)


if __name__ == "__main__":
    main()
