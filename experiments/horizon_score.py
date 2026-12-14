"""Immutable task/seed and checkpoint manifests, paired physical flight audits."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest, study
from day_train import FlightView, load_policy
from day_transfer import FAMILIES
from day_world import identity
from horizon import DISTANCES, DOC, Regional, available, forecast_context, offers, route
from horizon_train import ARMS, OUT, ROOT, SEEDS, path
from season_score import BASE, flight_view, pilot, weights

OFFSETS = {"train": 411000000, "validation": 412000000, "confirm": 413000000, "test": 414000000}
ALL = [*BASE.items(), *((arm, s) for arm in ARMS for s in SEEDS)]


def checkpoint(name, s):
    return weights(name, s) if name in BASE else path(name, s)


@lru_cache(12)
def policy(name, s, sha):
    if name in BASE:
        return pilot(name, s, sha)
    p = path(name, s)
    if digest(p) != sha:
        raise ValueError("Checkpoint changed")
    return load_policy("lstm", p), "residual", "lstm"


def choose(df):
    reps = dict(BASE)
    for arm in ARMS:
        g = df[df.name == arm].groupby("train_seed")[["finish", "safe", "score_time"]].sum()
        assert set(g.index) == set(SEEDS)
        reps[arm] = int(
            g.sort_values(["finish", "safe", "score_time"], ascending=[False, False, True]).index[1]
        )
    return reps


def jobs(stage, reps=None):
    if stage == "legacy":
        for i, sky in enumerate(("changing", "shifted")):
            for j, family in enumerate(FAMILIES):
                for k in range(2):
                    for n, s in reps.items():
                        yield (
                            stage,
                            f"{sky}-{family}",
                            415000000 + i * 10000 + j * 100 + k,
                            "legacy",
                            0,
                            n,
                            s,
                        )
        return
    split = stage if stage in OFFSETS else "test"
    pilots = {
        "train": [("autonomous", 0)],
        "confirm": list((reps or {}).items()),
        "plans": list((reps or {}).items()),
    }.get(stage, ALL)
    for i, (day, p) in enumerate(available(split)):
        seed = OFFSETS[split] + int(day[4:])
        change = ("decay" if i % 2 == 0 else "weaker") if stage == "deterioration" else "normal"
        choices = [60]
        if stage == "train":
            choices = DISTANCES
        if stage == "plans":
            schedule = json.loads((DOC / "schedule.json").read_text())
            choices = sorted({p.km, schedule[day]} - {60})
        for km in choices:
            for n, s in pilots:
                yield stage, day, seed, change, km, n, s


@torch.inference_mode()
def fly(job, sha):
    stage, day, seed, change, km, name, s = job
    model, strategy, arm = policy(name, s, sha)
    if change == "legacy":
        view = flight_view(day, seed, change, strategy, arm)
    else:
        p = replace(offers()[day][1], km=km)
        view = FlightView(Regional(p, seed, change), strategy, arm, forecast_context(p))
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    e = view.unwrapped
    if change != "legacy":
        assert np.allclose(np.array(audit.waypoints)[:, :2], route(p))
    sky = identity(e) if change != "legacy" else audit.fp
    state = None
    trace = []
    while True:
        tick = view.env.frame.panel.tick
        if tick % view.cadence == 0:
            act, state = model.predict(obs, state=state, deterministic=True)
        if stage in ("test", "deterioration", "plans") and tick % 5 == 0:
            a = e.state
            trace.append((a.x, a.y, a.alt, a.bank, a.airspeed))
        obs, _, term, trunc, info = audit.step(act)
        if term or trunc:
            break
    row = info["audit"]
    assert row["energy_error"] < 1e-6 and (not km or abs(row["km"] - km) < 1e-6)
    if trace:
        np.savez_compressed(
            OUT / "traces" / f"{day}-{change}-{km}-{name}-{s}.npz",
            trace=np.float32(trace),
            route=audit.waypoints,
        )
    audit.close()
    return dict(
        panel=stage,
        condition=day + "-" + change,
        day=day,
        seed=seed,
        change=change,
        name=name,
        train_seed=s,
        declared=km,
        sky=sky,
        finish=int(row["outcome"] == "finished"),
        **row,
    )


def freeze(stage, todo):
    sources = [
        Path(__file__),
        ROOT / "experiments/horizon.py",
        ROOT / "experiments/horizon_archive.py",
        DOC / "inventory.json",
        DOC / "forecast.npz",
        DOC / "verification.npz",
        DOC / "protocol.md",
        ROOT / "docs/season/calibration.json",
        ROOT / "models/autonomous_pilot/model.zip",
    ]
    if stage != "train":
        sources.extend([DOC / "training.json", DOC / "schedule.json", DOC / "model.json"])
    if stage in ("plans", "confirm", "legacy"):
        sources.append(DOC / "representatives.json")
    hashes = {}
    for name, s in sorted({j[-2:] for j in todo}):
        f = checkpoint(name, s)
        sha = digest(f)
        meta = f.parent / "run.json" if name in BASE else f.with_suffix(".json")
        if json.loads(meta.read_text())["sha256"] != sha:
            raise ValueError(f)
        hashes[f"{name}-{s}"] = sha
    lock = dict(
        inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        weights=hashes,
        jobs=len(todo),
    )
    manifest = DOC / f"{stage}.json"
    if manifest.exists() and json.loads(manifest.read_text()) != lock:
        raise ValueError("Different inputs in existing panel")
    manifest.write_text(json.dumps(lock, indent=2) + "\n")
    return hashes


def evaluate(stages, workers):
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in stages:
            reps = None
            if stage in ("plans", "confirm", "legacy"):
                reps = choose(pd.read_csv(DOC / "validation.csv"))
                assert reps == json.loads((DOC / "representatives.json").read_text())
            tasks = list(jobs(stage, reps))
            assert len(set(tasks)) == len(tasks) > 0
            hashes = freeze(stage, tasks)
            folder = OUT / stage
            folder.mkdir(exist_ok=True)
            rows = []
            futures = {}
            for j in tasks:
                f = folder / ("-".join(map(str, j)) + ".json")
                if f.exists():
                    rows.append(json.loads(f.read_text()))
                else:
                    futures[pool.submit(fly, j, hashes[f"{j[-2]}-{j[-1]}"])] = f
            print(stage, len(futures), "pending", flush=True)
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                tmp = futures[future].with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(futures[future])
                if len(rows) % 100 == 0:
                    print(stage, len(rows), flush=True)
            df = pd.DataFrame(rows).sort_values(["seed", "declared", "name", "train_seed"])
            assert df.groupby("seed").sky.nunique().eq(1).all()
            assert df.groupby(["seed", "declared"]).fingerprint.nunique().eq(1).all()
            df.to_csv(DOC / f"{stage}.csv", index=False)
            if stage == "validation":
                (DOC / "representatives.json").write_text(json.dumps(choose(df), indent=2) + "\n")
            print(stage, df.groupby("name")[["finish", "safe"]].sum().T.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stages",
        nargs="+",
        choices=["train", "validation", "confirm", "test", "deterioration", "plans", "legacy"],
    )
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    evaluate(args.stages, args.workers)
