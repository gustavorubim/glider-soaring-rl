"""Recreate the initial matched PPO trials and inputs for a new overnight campaign."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import candidate, execute, save, score, train  # noqa: E402

REVISIONS = {
    "control": "d198b4c",
    "sky_v1": "b4518a6",
    "audit_v1": "e7b5f05",
    "learn_v2": "21cbaa6",
    "supervisor_v1": "6331873",
    "imitation_v1": "bdb5665",
    "reflection_v1": "66b6b87",
    "streets_v1": "d687476",
    "kinematics_v1": "27529ea",
    "polar_v1": "5eb6561",
}


def prepare(root, warm):
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    snaps = root / "snapshots"
    snaps.mkdir(exist_ok=True)
    for name, short in REVISIONS.items():
        full = subprocess.check_output(
            ["git", "rev-parse", "--verify", short + "^{commit}"], cwd=EXP.parent, text=True
        ).strip()
        target = snaps / name
        if not target.exists():
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(target), full],
                cwd=EXP.parent,
                check=True,
            )
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=target, text=True
        ).strip()
        if actual != full:
            raise ValueError(f"wrong revision at {target}")
    dest = root / "inputs/warm"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.zip", "config.json"):
        if warm:
            data = (warm / name).read_bytes()
        else:
            data = subprocess.check_output(
                ["git", "show", f"ed8c29a:models/flight_review_warmstart/{name}"], cwd=EXP.parent
            )
        path = dest / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"conflicting reference at {path}")
        if not path.exists():
            path.write_bytes(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--warm-dir", type=Path, help="the original PR 14 warm-start model directory")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    r = a.root.resolve()
    prepare(r, a.warm_dir)
    if a.prepare_only:
        return
    sims = r / "snapshots"
    audit = sims / "audit_v1"
    cap = candidate(
        "cap",
        audit / "models/cloud_map_agent_cap/model.zip",
        audit / "models/cloud_map_agent_cap/config.json",
    )
    warm = candidate("warm", r / "inputs/warm/model.zip", r / "inputs/warm/config.json")
    specs = [
        (arm, seed)
        for arm in ("control", "long_discount", "weather", "weather_memory")
        for seed in (710, 711)
    ]

    def fit(spec):
        arm, seed = spec
        e = sims / ("control" if arm in ("control", "long_discount") else "sky_v1")
        f = r / "trials" / arm / f"seed{seed}"
        if not (f / "summary.json").exists():
            if f.exists():
                raise ValueError(f"partial prior run at {f}; inspect it before resuming")
            common = "--algo mlp --obs ego --frame-stack 4 --ego-wind --cloud-map --wind-frame course --energy-ld 34 --energy-wind --phi-cap 0 --init-model models/cloud_map_agent_cap/model.zip --lr 1e-5 --ent-coef 0 --n-steps 2048 --clip-range 0.2 --timesteps 750000 --eval-every 125000 --eval-episodes 2 --eval-seed-base 25000 --save-evals --threads 1".split()
            if arm in ("control", "long_discount"):
                common += ["--level", "currhard", "--eval-level", "test:boss", "--n-epochs", "10"]
                if arm == "long_discount":
                    common += ["--gamma", ".9995", "--pbrs"]
            else:
                common += [
                    "--level",
                    "night:balanced",
                    "--sky-profile",
                    "mixed",
                    "--eval-level",
                    "night:ordinary",
                    "--n-epochs",
                    "8",
                    "--target-kl",
                    ".015",
                ]
                if arm == "weather_memory":
                    common += ["--pilot-memory"]
            execute(
                r,
                f"{arm}-{seed}",
                [
                    sys.executable,
                    "-u",
                    "experiments/run.py",
                    "--out",
                    str(r / "trials"),
                    "--name",
                    arm,
                    "--seed",
                    str(seed),
                    *common,
                ],
                e,
            )
        return [
            candidate(f"{arm}.s{seed}.k{k}", f / "ckpt" / f"model_{k}.zip", f / "config.json")
            for k in (125000, 375000, 750000)
        ]

    with ThreadPoolExecutor(a.jobs) as pool:
        initial = [cap, warm, *[c for group in pool.map(fit, specs) for c in group]]

    def evaluate(c):
        return score(r, audit, c, "screen")

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(evaluate, initial))
    save(r / "initial_candidates.json", initial)

    def explore(pair):
        arm, s = pair
        level, opts = (
            ("recovery", ["--pilot-memory", "--lr", ".000015"])
            if arm == "recovery"
            else (
                "broad",
                [
                    "--speed-guidance",
                    "route",
                    "--gamma",
                    ".999",
                    "--lr",
                    ".000012",
                    "--finish-bonus",
                    "600",
                ],
            )
        )
        return train(r, sims / "learn_v2", arm, s, cap, level, "mixed", opts, 500000)

    with ThreadPoolExecutor(min(4, a.jobs)) as pool:
        extras = [
            c
            for group in pool.map(
                explore, [(n, s) for s in (810, 811) for n in ("recovery", "route_learning")]
            )
            for c in group
        ]
    save(r / "explore_candidates.json", extras)
    print(json.dumps(dict(initial=len(initial), additional=len(extras), root=str(r))))


if __name__ == "__main__":
    main()
