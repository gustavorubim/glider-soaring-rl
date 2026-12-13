"""Measure sensitivity to modest indicated-altitude offsets on the entire development ranking."""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run as run_process

from clearance_exposure import paired_profile, profile

NAMES = ("cap", "control.s711.k375000", "windtrial_sonde_log_mix.s7601.k125000")
BIASES = (0, -25, 25)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--policy", help="One registered checkpoint with a verified ranking replay.")
    p.add_argument("--bias", type=int, choices=BIASES)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve()
    engine = a.engine.resolve()
    sys.path[:0] = [str(engine / "experiments"), str(engine), str(Path(__file__).resolve().parent)]
    from lab import digest, measure, paired, read_rows, save

    from overnight.bench import replay
    from overnight.panels import cases

    out = root / "altimeter-comparison"
    out.mkdir(exist_ok=True)
    if a.policy:
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        if a.bias is None:
            p.error("one bias required with a policy")
        registry = json.loads((root / "state.json").read_text())["registry"]
        if a.policy not in registry:
            p.error("policy must be a registered checkpoint")
        reg = registry[a.policy]
        cfg = json.loads(Path(reg["config"]).read_text())
        cfg["altimeter_bias_m"] = a.bias
        model = PPO.load(reg["model"], device="cpu")
        ref_path = root / "bench/rank" / (a.policy + ".csv")
        meta = json.loads(ref_path.with_suffix(".json").read_text())
        if (
            meta["result_sha256"] != digest(ref_path)
            or meta["identity"]["model"] != digest(reg["model"])
            or meta["identity"]["config"] != digest(reg["config"])
        ):
            raise ValueError("ranking receipt mismatch")
        groups = {}
        for label, level, sky, seed in cases("rank"):
            groups.setdefault((label, level, sky), []).append(seed)
        rows = []
        for (label, level, sky), seeds in groups.items():
            rows.extend(replay(model, cfg, (label, level, sky, seeds), "route", True))
        path = out / f"{a.policy}.{a.bias:+d}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        got = read_rows(path)
        reference = read_rows(ref_path)
        paired(reference, got)
        if a.bias == 0:
            expected = {(r["condition"], r["seed"]): r for r in reference}
            for row in got:
                orig = expected[row["condition"], row["seed"]]
                if any(
                    orig[k] != row[k]
                    for k in (
                        "fingerprint",
                        "outcome",
                        "seconds",
                        "low_s",
                        "points",
                        "min_alt",
                        "circle_s",
                        "straight_s",
                    )
                ):
                    raise ValueError("zero-bias trace differs from canonical ranking")
        save(
            path.with_suffix(".json"),
            dict(
                score=measure(got),
                clearance=profile(got),
                vs_nominal=paired(reference, got),
                reserve_vs_nominal=paired_profile(reference, got),
                sha256=digest(path),
                model_sha256=reg["sha256"],
                offset_m=a.bias,
            ),
        )
        return

    def one(job):
        n, b = job
        dest = out / f"{n}.{b:+d}.json"
        with (out / f"{n}.{b:+d}.log").open("a") as log:
            run_process(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--root",
                    str(root),
                    "--engine",
                    str(engine),
                    "--policy",
                    n,
                    "--bias",
                    str(b),
                ],
                cwd=engine,
                check=True,
                stdout=log,
                stderr=log,
            )
        return n, b, json.loads(dest.read_text())

    result = {n: {} for n in NAMES}
    for offsets in [(0,), (-25, 25)]:
        with ThreadPoolExecutor(a.jobs) as pool:
            for n, b, values in pool.map(one, [(n, b) for b in offsets for n in NAMES]):
                result[n][b] = values
    save(root / "altimeter-sensitivity.json", result)


if __name__ == "__main__":
    main()
