"""Compare measured vertical wind shear, a speed-matched log profile and synthetic weather."""

import argparse
import fcntl
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import digest, measure, paired, save, score, train  # noqa: E402


def register(root, candidates):
    """Make each completed trial available to the next validation wave."""
    with (root / "imports.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        own = root / "observed_wind_candidates.json"
        previous = json.loads(own.read_text()) if own.exists() else []
        save(own, list({c["name"]: c for c in previous + candidates}.values()))
        merged = {}
        for p in sorted(root.glob("*_candidates.json")):
            if p.name != "initial_candidates.json":
                merged.update({c["name"]: c for c in json.loads(p.read_text())})
        save(root / "explore_candidates.json", list(merged.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--trainer", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    a = parser.parse_args()
    root, engine, audit = (p.resolve() for p in (a.root, a.trainer, a.audit))
    reg = json.loads((root / "state.json").read_text())["registry"]
    parent = reg["weather_memory.s711.k125000"]
    seeds = (7601, 7602)
    profiles = ("sonde_mix", "sonde_log_mix", "mixed")
    options = ["--pilot-memory", "--speed-guidance", "route", "--lr", ".000007", "--gamma", ".998"]
    plan = dict(
        parent=parent,
        seeds=seeds,
        profiles=profiles,
        steps=500000,
        checkpoints=[125000, 500000],
        level="night:balanced",
        options=options,
        screen_shift=43000000,
        wind_data_sha256=digest(engine / "soaring_rl/envs/data/tampa-winds-2026.json"),
    )
    save(root / "observed-wind-plan.json", plan)

    def fit(job):
        profile, seed = job
        models = train(
            root, engine, "windtrial_" + profile, seed, parent, "balanced", profile, options, 500000
        )
        if len(models) != 2:
            raise ValueError("missing planned checkpoint")
        for c in models:
            score(root, audit, c, "screen", shift=43000000)
        register(root, models)
        return models[-1]

    with ThreadPoolExecutor(a.jobs) as pool:
        fixed = list(pool.map(fit, [(profile, seed) for seed in seeds for profile in profiles]))
        policies = [reg["cap"], reg["warm"], parent, *fixed]
        development = dict(
            pool.map(lambda c: (c["name"], score(root, engine, c, "sonde_dev")), policies)
        )
        screen = dict(
            pool.map(
                lambda c: (c["name"], score(root, audit, c, "screen", shift=43000000)), policies
            )
        )
    result = {}
    for label in ("sonde_dev", "sonde_log_dev", "synthetic"):
        sample = (
            screen
            if label == "synthetic"
            else {
                n: [r for r in rows if r["condition"].endswith("@" + label)]
                for n, rows in development.items()
            }
        )
        result[label] = {
            n: dict(**measure(rows), vs_parent=paired(sample[parent["name"]], rows))
            for n, rows in sample.items()
        }
        for seed in seeds:
            measured = "windtrial_sonde_mix.s" + str(seed) + ".k500000"
            for control in ("sonde_log_mix", "mixed"):
                control_name = f"windtrial_{control}.s{seed}.k500000"
                result[label][measured]["vs_" + control] = paired(
                    sample[control_name], sample[measured]
                )
    save(root / "observed-wind-development.json", result)


if __name__ == "__main__":
    main()
