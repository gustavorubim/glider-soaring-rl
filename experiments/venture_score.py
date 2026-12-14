"""Independent physical scoring. The privileged core map exists only in the oracle branch."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from cockpit_train import digest, study
from day_train import BUDGET, FlightView, load_policy
from day_transfer import FAMILIES
from day_world import Motor, identity
from horizon import Regional, center, route
from pilot_panel import PilotPanel
from season import Sky, context
from season_score import BASE, pilot, weights
from venture_plan import DOC, ROOT, load_grid, offer
from venture_train import ARMS, OUT, SEEDS, STEPS, StrategicView, checkpoint

from soaring_rl.envs.clouds import cloud_map
from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv

OFFSETS = dict(validation=421000000, confirm=422000000, test=423000000)
STAGES = (
    "baselines",
    "alternatives",
    "fading_refs",
    "validation",
    "confirm",
    "primary",
    "fading",
    "legacy",
)


class StudySky(Regional):
    def __init__(self, p, seed, change):
        self.declared = p
        self.grid = load_grid("verification")[p.day]
        full = replace(p, km=120)
        Sky.__init__(self, full, center(self.grid), seed, change)
        previous = self.task_sampler
        self.task_sampler = lambda rng: dict(previous(rng), turnpoints=route(full)[1:-1].tolist())


def future_cues(e, horizon=90):
    f, s = e.thermals, e.state
    t = e.time + horizon
    pos = min(6, e.declared.hour - 17 + t / 3600)
    i = min(int(pos), 5)
    scale = e.pattern[i] * (1 - (pos - i)) + e.pattern[i + 1] * (pos - i)
    if e.change == "decay":
        scale *= max(0.2, min(1.0, 1 - (t - 600) / 1800))
    dx, dy = f.tilt(s.alt)
    u, v = e.wind.get_wind_at_altitude(e._drift_height)
    return SimpleNamespace(
        x=f._thermal_x + dx + horizon * u,
        y=f._thermal_y + dy + horizon * v,
        s=e.initial_peak
        * scale
        * f.pulse(t)
        * np.clip((1 - s.alt / f._thermal_top_alt) / 0.6, 0, 1),
    )


def oracle_control(motor, frame, e):
    s = e.state
    cues = cloud_map(future_cues(e), *e.field_xy(s.x, s.y), s.heading, e.thermals.bounds)
    return motor.read(replace(frame, clouds=tuple(cues)))


def choose(df):
    result = {}
    for a in ARMS:
        sub = df[df.name == a]
        agg = sub.groupby("budget")[["finish", "safe", "score_time"]].sum().reset_index()
        result[a] = int(
            agg.sort_values(
                ["finish", "safe", "score_time", "budget"], ascending=[False, False, True, True]
            ).budget.iloc[0]
        )
    result["one"] = BUDGET
    reps = {}
    for a, b in result.items():
        sub = df[(df.name == ("recurrent" if a == "one" else a)) & (df.budget == b)]
        rank = sub.groupby("train_seed")[["finish", "safe", "score_time"]].sum().reset_index()
        assert set(rank.train_seed) == set(SEEDS)
        reps[a] = int(
            rank.sort_values(
                ["finish", "safe", "score_time", "train_seed"], ascending=[False, False, True, True]
            ).train_seed.iloc[1]
        )
    return dict(budget=result, seed=reps)


def jobs(stage, selection=None):
    refs = [(n, 0, 0) for n in BASE]
    if stage == "validation":
        models = [(n, s, b) for n in ARMS for s in SEEDS for b in STEPS]
    elif stage in ("baselines", "fading_refs", "alternatives"):
        models = refs + ([] if stage == "alternatives" else [("oracle", 0, 0)])
    else:
        models = []
        for n, b in selection["budget"].items():
            if n == "recurrent" and b == BUDGET:
                continue  # This arm and 'one' are the same checkpoint. Report both from one flight.
            for s in SEEDS if stage == "primary" else [selection["seed"][n]]:
                models.append((n, s, b))
        if stage in ("confirm", "legacy"):
            models += refs
        if stage == "primary" and selection["budget"]["recurrent"] != STEPS[-1]:
            models.extend(("terminal", s, STEPS[-1]) for s in SEEDS)
    if stage == "legacy":
        for i, sky in enumerate(("changing", "shifted")):
            for j, family in enumerate(FAMILIES):
                for k in range(2):
                    for m in models:
                        yield (
                            stage,
                            sky + "-" + family,
                            425000000 + i * 10000 + j * 100 + k,
                            "legacy",
                            0,
                            *m,
                        )
        return
    split = stage if stage in OFFSETS else "test"
    fading = stage.startswith("fading")
    months = set()
    for row in json.loads((DOC / "schedule.json").read_text()):
        if row["split"] != split or not row["launch"]:
            continue
        d = row["day"]
        if fading and d[:6] in months:
            continue
        months.add(d[:6])
        sizes = [40, 60] if fading else [60]
        if stage == "alternatives":
            sizes = sorted({row["v1"], row["v2"]} - {60})
        for rep in range(2 if split == "test" else 1):
            seed = OFFSETS[split] + rep * 1000000 + int(d[4:])
            for size in sizes:
                for m in models:
                    yield stage, d, seed, "decay" if fading else "normal", size, *m


def model_file(n, s, b):
    if n == "oracle":
        n = "autonomous"
    return (
        weights(n, s)
        if n in BASE
        else checkpoint("recurrent" if n in ("one", "terminal") else n, s, b)
    )


@lru_cache(26)
def policy(n, s, b, sha):
    if n == "oracle":
        return None, "privileged", "oracle"
    if n in BASE:
        return pilot(n, s, sha)
    f = model_file(n, s, b)
    if digest(f) != sha:
        raise ValueError(f)
    arm = "manager" if n == "strategic" else "lstm"
    return load_policy(arm, f), "residual", arm


def view_for(day, seed, change, km, n, strategy, arm):
    if change == "legacy":
        sky, family = day.split("-")
        env = SoaringEnv(task_sampler=NIGHT_LEVELS[family], sky_profile=sky, energy_exchange=True)
        ctx = None
    else:
        p = replace(offer(day), km=km)
        env = StudySky(p, seed, change)
        ctx = context(p, center(load_grid("forecast")[day]))
    if n == "oracle":
        return PilotPanel(env, groups=())
    if n == "strategic":
        return StrategicView(env, ctx)
    return FlightView(env, strategy, arm, ctx)


def trace_path(job):
    return OUT / "traces" / ("-".join(map(str, job)) + ".npz")


@torch.inference_mode()
def fly(job, sha):
    stage, day, seed, change, km, name, s, b = job
    model, strategy, arm = policy(name, s, b, sha)
    view = view_for(day, seed, change, km, name, strategy, arm)
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    e = view.unwrapped
    sky = identity(e) if km else audit.fp
    motor = Motor() if name == "oracle" else None
    state = None
    trace = []
    while True:
        tick = e.step_count
        if motor is not None:
            act = oracle_control(motor, view.frame, e)
        elif tick % view.cadence == 0:
            act, state = model.predict(obs, state=state, deterministic=True)
        if stage not in ("validation", "confirm", "legacy") and tick % 5 == 0:
            a = e.state
            trace.append((a.x, a.y, a.alt, a.bank, a.airspeed))
        obs, _, term, trunc, info = audit.step(act)
        if term or trunc:
            break
    r = info["audit"]
    assert r["energy_error"] < 1e-6 and (not km or abs(r["km"] - km) < 1e-6)
    if trace:
        np.savez_compressed(trace_path(job), trace=np.float32(trace), route=audit.waypoints)
    audit.close()
    return dict(
        panel=stage,
        day=day,
        condition=f"{day}-{change}-{km}",
        seed=seed,
        change=change,
        declared=km,
        name=name,
        train_seed=s,
        budget=b,
        sky=sky,
        finish=int(r["outcome"] == "finished"),
        **r,
    )


def freeze(stage, tasks):
    sources = [
        Path(__file__),
        *(
            ROOT / "experiments" / f
            for f in ("venture_plan.py", "venture_train.py", "venture_weather.py", "horizon.py")
        ),
        *(
            DOC / k
            for k in (
                "protocol.md",
                "schedule.json",
                "forecast.npz",
                "verification.npz",
                "inventory.json",
                "model.json",
                "cloud.npz",
                "terrain.npz",
                "solar.npz",
            )
        ),
        weights("autonomous", 0),
    ]
    if stage not in STAGES[:3]:
        sources.append(DOC / "training.json")
    if stage not in STAGES[:4]:
        sources.append(DOC / "selection.json")
    hashes = {}
    for n, s, b in sorted({j[-3:] for j in tasks}):
        f = model_file(n, s, b)
        meta = f.with_suffix(".json") if s else f.parent / "run.json"
        sha = digest(f)
        if sha != json.loads(meta.read_text())["sha256"]:
            raise ValueError(f)
        hashes[f"{n}-{s}-{b}"] = sha
    lock = dict(
        inputs={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        models=hashes,
        jobs=len(tasks),
    )
    p = DOC / f"{stage}.json"
    if p.exists() and json.loads(p.read_text()) != lock:
        raise ValueError(f"Existing {stage} lock differs")
    p.write_text(json.dumps(lock, indent=2) + "\n")
    return hashes


def run(stages, workers):
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in stages:
            selection = None
            if stage not in STAGES[:4]:
                selection = choose(pd.read_csv(DOC / "validation.csv"))
                assert selection == json.loads((DOC / "selection.json").read_text())
            tasks = list(jobs(stage, selection))
            assert len(set(tasks)) == len(tasks) > 0
            hashes = freeze(stage, tasks)
            directory = OUT / stage
            directory.mkdir(exist_ok=True)
            rows = []
            pending = {}
            for job in tasks:
                f = directory / ("-".join(map(str, job)) + ".json")
                if f.exists():
                    rows.append(json.loads(f.read_text()))
                else:
                    token = "-".join(map(str, job[-3:]))
                    pending[pool.submit(fly, job, hashes[token])] = f
            print(stage, len(tasks), len(pending), "pending", flush=True)
            for fut in as_completed(pending):
                row = fut.result()
                tmp = pending[fut].with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(pending[fut])
                rows.append(row)
                if len(rows) % 100 == 0:
                    print(stage, len(rows), flush=True)
            df = pd.DataFrame(rows).sort_values(
                ["seed", "declared", "name", "train_seed", "budget"]
            )
            assert df.groupby("seed").sky.nunique().eq(1).all()
            assert df.groupby(["seed", "declared"]).fingerprint.nunique().eq(1).all()
            df.to_csv(DOC / f"{stage}.csv", index=False)
            if stage == "validation":
                choice = choose(df)
                print(choice, flush=True)
                (DOC / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
            print(stage, df.groupby("name")[["finish", "safe"]].sum().T.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stages, args.workers)
