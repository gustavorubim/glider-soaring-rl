"""Train alternative pilots and score them beside both frozen references."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import benchmark as bench
import torch
from benchmark import ROOT
from cockpit_train import PACKAGE, digest
from day_train import (
    BUDGET,
    COCKPIT,
    STRATEGIES,
    FlightView,
    cockpit_contract,
    load_cockpit,
    load_policy,
    train,
)
from day_world import REPORT, Day, archive, identity, offers, parent, study
from overnight.efficiency import shared_efficiency

RUNS = ROOT / "experiments/results/pilots"
METHODS = {
    "ppo": "ppo",
    "sac": "sac",
    "recurrent-ppo": "lstm",
    "td3": "td3",
    "sac-balanced": "balanced",
    "sac-recovery": "recovery",
    "sac-both": "both",
    "ppo-manager": "manager",
}


def run_folder(name):
    if not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use letters, numbers, - or _ in the run name")
    return RUNS / name


def schedule(args):
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.algorithms)) != len(args.algorithms):
        raise ValueError("Duplicate algorithm or seed")
    if any(not 0 <= s <= 2999 for s in args.seeds):
        raise ValueError("Seed IDs must be in 0..2999")
    # Give each ID a separate block of simulator seeds, even for adjacent IDs.
    arms = [METHODS[a] for a in args.algorithms]
    if "manager" in arms and args.strategy != "residual":
        raise ValueError("ppo-manager requires --strategy residual")
    block = 8192 if "manager" in arms else (2048 if args.strategy == "residual" else 512)
    minimum = 8192 if "manager" in arms else 2 * block
    if args.seconds % block or args.seconds < minimum:
        raise ValueError(
            f"Use multiples of {block} nominal seconds, at least {minimum}"
        )
    return [(a, 400000000 + 1000000 * s) for a in arms for s in args.seeds]


def contract():
    return {"cockpit": cockpit_contract(), "forecast": digest(REPORT / "forecast.csv")}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def run_train(args):
    jobs = schedule(args)
    folder = run_folder(args.run)
    spec = contract()
    folder.mkdir(parents=True, exist_ok=False)
    worker = partial(train, strategy=args.strategy, budget=args.seconds, folder=folder)
    with ProcessPoolExecutor(
        max_workers=min(len(jobs), args.workers), initializer=bench.one_thread
    ) as pool:
        runs = list(pool.map(worker, jobs))
    if contract() != spec:
        raise ValueError("Inputs changed during training")
    write(
        folder / "run.json",
        dict(
            strategy=args.strategy,
            seed_ids=args.seeds,
            seconds=args.seconds,
            contract=spec,
            runs=runs,
        ),
    )
    for r in runs:
        print(r["arm"], r["train_seed"], r["seconds"], "s", r["updates"], "updates")
    print(folder)


def cases(panel):
    if panel in ("validation", "test"):
        return [c for c in offers(panel) if c[3] == 18]
    days = list(archive()["development"])
    if panel == "demo":
        return [("development", days[i], 361000000 + i, 18, d) for i, d in enumerate((33, 60))]
    if panel == "confirm":
        return [
            ("development", day, 362000000 + i * 100 + j, 18, d)
            for i, day in enumerate(days)
            for j in range(2)
            for d in (33, 60)
        ]
    raise ValueError("Unknown panel")


def entries(names):
    pilots = {
        "autonomous": ("autonomous", "ppo", PACKAGE / "model.zip"),
        "cockpit": ("residual", "balanced", COCKPIT / "model.zip"),
    }
    for name in names:
        folder = run_folder(name)
        spec = json.loads((folder / "run.json").read_text())
        if spec["contract"] != contract():
            raise ValueError(f"Input contract changed for {name}")
        for r in spec["runs"]:
            a, s = r["arm"], int(r["train_seed"])
            if a not in METHODS.values() or spec["strategy"] != r["strategy"]:
                raise ValueError("Unknown checkpoint specification")
            key = f"{name}/{a}-{s}"
            path = folder / f"{a}-{s}.zip"
            if key in pilots or digest(path) != r["sha256"]:
                raise ValueError(f"Duplicate or changed checkpoint {key}")
            pilots[key] = (spec["strategy"], a, path)
    return {k: (v[0], v[1], v[2], digest(v[2])) for k, v in pilots.items()}


@lru_cache(8)
def policy(name, arm, path, sha):
    if digest(path) != sha:
        raise ValueError(f"Checkpoint changed before scoring {name}")
    if name == "autonomous":
        return parent()
    if name == "cockpit":
        return load_cockpit()
    return load_policy(arm, path)


@torch.inference_mode()
def flight(job):
    c, name, (strategy, arm, path, sha) = job
    split, day, seed, h, d = c
    model = policy(name, arm, path, sha)
    view = FlightView(Day(c), strategy, arm, c)
    audit = study.AuditedFlight(view, zero_reward=True)
    try:
        obs, _ = audit.reset(seed=seed)
        sky = identity(view.unwrapped)
        state = None
        while True:
            if view.env.frame.panel.tick % view.cadence == 0:
                action, state = model.predict(obs, state=state, deterministic=True)
            obs, _, done, truncated, info = audit.step(action)
            if done or truncated:
                break
        row = info["audit"]
        if row["energy_error"] >= 1e-6 or abs(row["km"] - d) > 1e-5:
            raise ValueError("Flight failed physical checks")
        return dict(
            agent=name,
            strategy=strategy,
            arm=arm,
            day=day,
            split=split,
            condition=f"{h}-{d}",
            seed=seed,
            sky=sky,
            **row,
        )
    finally:
        audit.close()


def summarize(rows):
    ref = [r for r in rows if r["agent"] == "autonomous"]
    results = {}
    for name in dict.fromkeys(r["agent"] for r in rows):
        other = [r for r in rows if r["agent"] == name]
        paired = shared_efficiency(ref, other)
        if any(x["sky"] != y["sky"] for x, y in zip(ref, other, strict=True)):
            raise ValueError("Unmatched atmosphere")
        results[name] = {**bench.totals(other), **paired}
    return results


def compare(args):
    pilots = entries(args.runs)
    starts = cases(args.panel)
    jobs = [(c, k, v) for c in starts for k, v in pilots.items()]
    output = run_folder(args.out)
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "lock.json",
        dict(
            panel=args.panel,
            cases=starts,
            contract=contract(),
            pilots={
                k: dict(
                    strategy=v[0], arm=v[1], file=v[2].relative_to(ROOT).as_posix(), sha256=v[3]
                )
                for k, v in pilots.items()
            },
        ),
    )
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)), initializer=bench.one_thread
    ) as pool:
        rows = list(pool.map(flight, jobs))
    results = summarize(rows)
    bench.write_csv(output / "flights.csv", rows)
    write(output / "scores.json", results)
    for name, r in results.items():
        print(
            f"{name}  {r['finishes']}/{r['starts']} finished  {r['reserve_finishes']} reserve  {r['landouts']} floor exits  {r['timeouts']} timeouts"
        )
    print(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("train", help="Freeze one or more new pilots in an isolated run")
    t.add_argument("--run", required=True)
    t.add_argument("--strategy", choices=STRATEGIES, default="residual")
    t.add_argument("--algorithms", nargs="+", choices=METHODS, default=["ppo", "sac"])
    t.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    t.add_argument(
        "--seconds", type=int, default=BUDGET, help="Nominal simulated seconds per pilot"
    )
    t.set_defaults(func=run_train)
    b = sub.add_parser("compare", help="Compare both packaged pilots and optional training runs")
    b.add_argument("--runs", nargs="+", default=[])
    b.add_argument("--panel", choices=["demo", "validation", "confirm", "test"], default="demo")
    b.add_argument("--out", required=True)
    b.set_defaults(func=compare)
    for cmd in (t, b):
        cmd.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    try:
        args.func(args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
