"""Fly the same frozen pilot in reference weather with each existing speed response."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.bench import replay  # noqa: E402
from overnight.lab import digest, measure, paired, read_rows, save  # noqa: E402
from overnight.panels import cases  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--factorial",
        action="store_true",
        help="cross each acceleration limit with both altitude updates",
    )
    a = p.parse_args()
    root = a.root.resolve()
    c = json.loads((root / "state.json").read_text())["registry"][a.policy]
    path = root / "bench/rank" / (a.policy + ".csv")
    receipt = json.loads(path.with_suffix(".json").read_text())
    if not (
        receipt["result_sha256"] == digest(path)
        and receipt["identity"]["model"] == c["sha256"] == digest(c["model"])
        and receipt["identity"]["config"] == c["config_sha256"] == digest(c["config"])
    ):
        raise ValueError("canonical ranking identity mismatch")
    recorded = {(r["condition"], r["seed"]): r for r in read_rows(path)}
    groups = defaultdict(list)
    for condition, level, sky, seed in cases("rank"):
        if sky == "reference":
            groups[condition, level, sky].append(seed)
    torch.set_num_threads(1)
    model = PPO.load(c["model"], device="cpu")
    cfg = json.loads(Path(c["config"]).read_text())
    flights = {}
    compare_keys = ("fingerprint", "outcome", "seconds", "min_alt", "low_s", "points", "circle_s")
    responses = [("reference", False, None), ("energy_exchange", True, None)]
    archived = {}
    if a.factorial:
        old = root / "static-airframe" / (a.policy + ".csv")
        receipt = json.loads(old.with_suffix(".json").read_text())
        if receipt["result_sha256"] != digest(old) or receipt["model_sha256"] != c["sha256"]:
            raise ValueError("original speed-response trial has a different identity")
        archived = {(r["response"], r["condition"], r["seed"]): r for r in read_rows(old)}
        if len(archived) != 64:
            raise ValueError("incomplete original speed-response trial")
        responses.extend(
            [("slow_reference_altitude", False, 0.8), ("fast_energy_exchange", True, 2.0)]
        )
    for arm, coupled, acceleration in responses:
        rows = []
        for group, seeds in groups.items():
            rows.extend(
                replay(
                    model,
                    cfg,
                    (*group, seeds),
                    "route",
                    True,
                    energy_exchange=coupled,
                    command_acceleration=acceleration,
                )
            )
        for row in rows:
            ref = recorded[row["condition"], str(row["seed"])]
            if archived and acceleration is None:
                original = archived[arm, row["condition"], str(row["seed"])]
                if any(str(row[k]) != original[k] for k in compare_keys):
                    raise ValueError(
                        "normal-response replay disagrees with the original paired study"
                    )
            keys = compare_keys if arm == "reference" else ("fingerprint",)
            if any(str(row[k]) != ref[k] for k in keys) or row["changing"]:
                raise ValueError("reference replay differs from original scenario or endpoint")
            if coupled and (row["energy_error"] is None or row["energy_error"] > 1e-6):
                raise ValueError("coupled flight lacks a verified energy balance")
        flights[arm] = rows
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["response", *flights["reference"][0]], lineterminator="\n"
        )
        writer.writeheader()
        for arm, rows in flights.items():
            writer.writerows(dict(response=arm, **r) for r in rows)
    save(
        a.out.with_suffix(".json"),
        dict(
            policy=a.policy,
            model_sha256=c["sha256"],
            source_rank_sha256=receipt["result_sha256"],
            result_sha256=digest(a.out),
            scores={arm: measure(rows) for arm, rows in flights.items()},
            coupled_vs_reference=paired(flights["reference"], flights["energy_exchange"]),
        ),
    )


if __name__ == "__main__":
    main()
