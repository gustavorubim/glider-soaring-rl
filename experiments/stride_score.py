"""Frozen physical evaluation. The planner can add flights only for new distances."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest, study
from day_train import load_policy
from day_transfer import FAMILIES
from day_world import identity
from season_score import BASE, Turns, pilot, weights
from stride_train import ARMS, BUDGET, DOC, OUT, ROOT, SEEDS, path, plane
from venture_score import view_for
from venture_train import checkpoint

OLD = ROOT / "docs/venture"
REFS = (*BASE, "strategic")
NAMES = (*REFS, *ARMS)
STAGES = ("ref_fit", "reference", "new_fit", "candidates", "routes")
KEYS = ["panel", "day", "seed", "change", "declared", "name", "train_seed"]
OFFSETS = dict(train=433000000, confirm=434000000, test=435000000)


def read(name):
    return pd.read_csv(DOC / f"{name}.csv", dtype={"day": str})


def calendar(split):
    return [r for r in json.loads((OLD / "schedule.json").read_text()) if r["split"] == split]


def seeds(name):
    return (0,) if name in BASE else SEEDS


def jobs(stage):
    names = REFS if stage.startswith("ref") else NAMES if stage == "routes" else ARMS
    routes = (
        {(r.day, r.name): int(r.km) for r in read("declarations").itertuples()}
        if stage == "routes"
        else {}
    )
    if stage.endswith("_fit"):
        for i, row in enumerate(calendar("train")):
            day = row["day"]
            for km in (40, 60, 80):
                for n in names:
                    ss = seeds(n)
                    yield (
                        "train",
                        day,
                        OFFSETS["train"] + int(day[4:]),
                        "normal",
                        km,
                        n,
                        ss[i % len(ss)],
                    )
        return
    for split in ("confirm", "test"):
        if split == "confirm" and stage == "routes":
            continue
        seen = set()
        for row in calendar(split):
            if not row["launch"]:
                continue
            day = row["day"]
            first = day[:6] not in seen
            seen.add(day[:6])
            for draw in range(2 if split == "test" else 1):
                seed = OFFSETS[split] + draw * 1000000 + int(day[4:])
                for n in names:
                    for s in seeds(n):
                        if stage == "routes":
                            for km in sorted({row["v2"], routes[day, n]} - {60}):
                                yield "routes", day, seed, "normal", km, n, s
                        else:
                            yield (
                                "primary" if split == "test" else "confirm",
                                day,
                                seed,
                                "normal",
                                60,
                                n,
                                s,
                            )
                            if split == "test" and first:
                                yield "fading", day, seed, "decay", 60, n, s
    if stage != "routes":
        for i, sky in enumerate(("changing", "shifted")):
            for j, family in enumerate(FAMILIES):
                for k in range(2):
                    for n in names:
                        for s in seeds(n):
                            yield (
                                "legacy",
                                sky + "-" + family,
                                437000000 + i * 10000 + j * 100 + k,
                                "legacy",
                                0,
                                n,
                                s,
                            )


def trace_path(job):
    return OUT / "traces" / ("-".join(map(str, job)) + ".npz")


@lru_cache(16)
def policy(n, s, f, sha):
    if digest(f) != sha:
        raise ValueError(f)
    return pilot(n, s, sha) if n in BASE else (load_policy("manager", f), "residual", "manager")


@torch.inference_mode()
def fly(job, f, sha):
    panel, day, seed, change, km, n, s = job
    model, strategy, arm = policy(n, s, f, sha)
    view = (
        view_for(day, seed, change, km, n, strategy, arm)
        if n in BASE
        else plane(n, day, seed, change, km)
    )
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    e = view.unwrapped
    sky = identity(e) if km else audit.fp
    turns = Turns()
    trace = []
    while True:
        tick = e.step_count
        if tick % view.cadence == 0:
            act, _ = model.predict(obs, deterministic=True)
        a = e.state
        if panel in ("primary", "fading", "legacy", "routes") and tick % 5 == 0:
            trace.append((a.x, a.y, a.alt, a.bank, a.airspeed))
        obs, _, term, trunc, info = audit.step(act)
        turns.update(e, a, None)
        if term or trunc:
            break
    r = info["audit"]
    assert r["energy_error"] < 1e-6 and (not km or abs(r["km"] - km) < 1e-6)
    if trace:
        np.savez_compressed(trace_path(job), trace=np.float32(trace), route=audit.waypoints)
    audit.close()
    return dict(
        zip(KEYS, job, strict=True),
        condition=f"{day}-{change}-{km}",
        sky=sky,
        finish=int(r["outcome"] == "finished"),
        turn_s=turns.stats()["turn_s"],
        flat_s=turns.flat,
        turn_gain=turns.net,
        **r,
    )


def freeze(stage, tasks):
    src = [
        Path(__file__),
        DOC / "protocol.md",
        ROOT / "experiments/stride_train.py",
        *(
            OLD / f
            for f in (
                "training.json",
                "schedule.json",
                "inventory.json",
                "forecast.npz",
                "verification.npz",
            )
        ),
        *(
            ROOT / "experiments" / f
            for f in (
                "venture_score.py",
                "venture_train.py",
                "horizon.py",
                "season.py",
                "season_score.py",
            )
        ),
        weights("autonomous", 0),
    ]
    original = stage.startswith("ref") and not (OUT / f"strategic-{SEEDS[0]}.zip").exists()
    training = (OLD if original else DOC) / "training.json"
    if not original:
        src.append(training)
    if stage == "routes":
        src.extend(
            [DOC / "declarations.csv", DOC / "planner.json", ROOT / "experiments/stride_plan.py"]
        )
    meta = json.loads(training.read_text())["runs"]
    models = {}
    for n, s in sorted({job[-2:] for job in tasks}):
        if n in BASE:
            f = weights(n, s)
            row = json.loads((f.parent / "run.json").read_text())
        else:
            row = next(
                r
                for r in meta
                if r["name"] == n and r["train_seed"] == s and r.get("budget", BUDGET) == BUDGET
            )
            f = checkpoint(n, s, BUDGET) if original or row.get("reused") else path(n, s)
        assert digest(f) == row["sha256"]
        models[(n, s)] = (f, row["sha256"])
    lock = dict(
        inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in src},
        models={f"{n}-{s}": v[1] for (n, s), v in models.items()},
        jobs=len(tasks),
    )
    file = DOC / f"{stage}.json"
    if file.exists() and json.loads(file.read_text()) != lock:
        raise ValueError("Scoring inputs changed")
    file.write_text(json.dumps(lock, indent=2) + "\n")
    return models


def run(stages, workers):
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in stages:
            tasks = list(jobs(stage))
            assert len(set(tasks)) == len(tasks) > 0
            models = freeze(stage, tasks)
            folder = OUT / stage
            folder.mkdir(exist_ok=True)
            rows = []
            pending = {}
            for job in tasks:
                f = folder / ("-".join(map(str, job)) + ".json")
                if f.exists():
                    rows.append(json.loads(f.read_text()))
                else:
                    pending[pool.submit(fly, job, *models[job[-2:]])] = f
            print(stage, len(tasks), len(pending), "pending", flush=True)
            for fut in as_completed(pending):
                row = fut.result()
                tmp = pending[fut].with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(pending[fut])
                rows.append(row)
                if len(rows) % 200 == 0:
                    print(stage, len(rows), flush=True)
            df = pd.DataFrame(rows).sort_values(KEYS)
            assert df.groupby(["seed", "change"]).sky.nunique().eq(1).all()
            df.to_csv(DOC / f"{stage}.csv", index=False)
            print(
                stage,
                df.groupby(["panel", "name"])[["finish", "safe"]].sum().to_string(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.stages, args.workers)
