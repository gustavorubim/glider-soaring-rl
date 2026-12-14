"""Paired flight, sensor and environmental sensitivity tests. No changes to packaged pilots."""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from altair_train import ARMS, DOC, OUT, PPO, ROOT, SEEDS, Direct, file, legacy, regional
from cockpit_train import digest, study
from day_train import FlightView
from day_world import identity
from season_score import BASE, Turns, weights
from stride_score import KEYS, policy
from stride_score import jobs as original_jobs
from stride_score import seeds as original_seeds
from stride_train import path as previous
from venture_train import STEPS, StrategicView, checkpoint

OLD = ROOT / "docs/stride"
REFS = ("autonomous", "cockpit", "strategic", "mixed")
TESTS = ("noise", "delay", "clouds", "thermal", "drag", "joint")
STAGES = ("controls", "direct", "stress")


def read(stage):
    return pd.read_csv(DOC / f"{stage}.csv", dtype={"day": str})


def references():
    df = pd.concat(
        [pd.read_csv(OLD / f"{k}.csv", dtype={"day": str}) for k in ("reference", "candidates")],
        ignore_index=True,
    )
    return df[df.name.isin(REFS)].copy()


def perturbation(seed):
    rng = np.random.default_rng([seed, 455])
    return dict(
        delay=int(rng.integers(2, 6)),
        bias=float(rng.uniform(-0.35, 0.35)),
        tas=float(rng.uniform(-1, 1)),
        scale=float(rng.uniform(0.6, 0.85)),
        density=float(rng.uniform(0.75, 1.15)),
        drag=float(rng.uniform(1.08, 1.23)),
        visible=float(rng.uniform(0.3, 0.65)),
    )


class Degraded:
    """Alter indicated inputs before every consumer, including a frozen tactical motor."""

    def __init__(self, panel, seed, mode):
        self.panel = panel
        self.original = panel.pipeline
        self.seed = seed
        self.params = perturbation(seed)
        self.mode = mode
        self.noise_rng = np.random.default_rng([seed, 456])

    @property
    def rng(self):
        return self.original.rng

    @rng.setter
    def rng(self, value):
        # CockpitPanel supplies the settings stream on reset.
        self.original.rng = value

    def reset(self):
        self.history = deque(maxlen=self.params["delay"] + 1)
        self.original.reset()

    def observe(self, f):
        a = f.panel
        cloud = f.clouds
        if self.mode in ("noise", "joint"):
            gross, netto, h, v, u, w = self.noise_rng.standard_normal(6)
            a = replace(
                a,
                gross=a.gross + self.params["bias"] + 0.23 * gross,
                netto=a.netto + self.params["bias"] + 0.23 * netto,
                altitude=a.altitude + 4 * h,
                tas=a.tas + self.params["tas"] + 0.4 * v,
                wind_e=a.wind_e + 0.65 * u,
                wind_n=a.wind_n + 0.65 * w,
            )
        if self.mode in ("delay", "joint"):
            self.history.append(a)
            last = self.history[0]
            a = replace(
                a,
                gross=last.gross,
                netto=last.netto,
                wind_e=last.wind_e,
                wind_n=last.wind_n,
                sample_tick=last.sample_tick,
            )
        if self.mode in ("clouds", "joint"):
            rng = np.random.default_rng([self.seed, 457, a.tick // 60])
            mask = rng.random(49) < self.params["visible"]
            cells = np.where(mask, np.asarray(cloud), 0.0)
            false = int(rng.integers(49))
            cells[false] = max(cells[false], rng.uniform(0.15, 0.8))
            cloud = tuple(cells)
        self.panel.frame = replace(f, panel=a, clouds=cloud)
        return self.original.observe(self.panel.frame)


def disturb(view, seed, mode):
    e = view.unwrapped
    p = perturbation(seed)
    if mode in ("thermal", "joint"):
        prior = e.task_sampler

        def sample(rng):
            d = prior(rng)
            return dict(
                d,
                thermal_radius=d["thermal_radius"] * p["scale"],
                thermal_density=d["thermal_density"] * p["density"],
            )

        e.task_sampler = sample
    if mode in ("drag", "joint"):
        e.response = replace(e.response, drag_factor=p["drag"])
    if mode in ("noise", "delay", "clouds", "joint"):
        view.env.pipeline = Degraded(view.env, seed, mode)


def jobs(stage):
    names = REFS if stage == "controls" else ARMS
    first = True
    for p, d, seed, c, km, n, _ in original_jobs("reference"):
        if n != "autonomous":
            continue
        if stage == "direct":
            panels = [p]
        elif p == "fading" and seed < 436000000:
            panels = list(TESTS)
            c = "normal"
            if first and stage == "controls":
                panels.append("recheck")
                first = False
        else:
            continue
        for panel in panels:
            for pilot in names:
                for s in original_seeds(pilot) if pilot in REFS else SEEDS:
                    yield panel, d, seed, c, km, pilot, s


def trace_path(job):
    return OUT / "traces" / ("-".join(map(str, job)) + ".npz")


def baseline_file(name, s):
    if name in BASE:
        return weights(name, s)
    return checkpoint(name, s, STEPS[-1]) if name == "strategic" else previous(name, s)


def freeze(stage, tasks):
    src = [
        Path(__file__),
        DOC / "protocol.md",
        ROOT / "experiments/altair_train.py",
        ROOT / "experiments/altair_samples.py",
        OLD / "reference.csv",
        OLD / "candidates.csv",
        OLD / "manifest.json",
        ROOT / "experiments/overnight/audit.py",
        ROOT / "soaring_rl/envs/soaring_env.py",
        ROOT / "soaring_rl/envs/realism.py",
    ]
    if stage == "controls":
        models = {}
        inventory = json.loads((OLD / "manifest.json").read_text())
        for label in ("reference", "candidates"):
            for suffix in (".json", ".csv"):
                f = OLD / (label + suffix)
                assert digest(f) == inventory[f.relative_to(ROOT).as_posix()]
            lock = json.loads((OLD / f"{label}.json").read_text())
            for key, h in lock["inputs"].items():
                assert digest(ROOT / key) == h, key
            models.update(lock["models"])
    else:
        src.append(DOC / "training.json")
        models = {
            f"{r['name']}-{r['train_seed']}": r["sha256"]
            for r in json.loads((DOC / "training.json").read_text())["runs"]
        }
    files = {}
    for n, s in sorted(set(j[-2:] for j in tasks)):
        f = baseline_file(n, s) if stage == "controls" else file(n, s)
        sha = digest(f)
        assert sha == models[f"{n}-{s}"], f
        files[n, s] = (f, sha)
    record = dict(
        inputs={f.relative_to(ROOT).as_posix(): digest(f) for f in src},
        jobs=len(tasks),
        models={f"{n}-{s}": sha for (n, s), (_, sha) in files.items()},
    )
    dest = DOC / f"{stage}.json"
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise ValueError(f"Changed inputs for {stage}")
    dest.write_text(json.dumps(record, indent=2) + "\n")
    return files


@lru_cache(24)
def load(n, s, f, sha):
    if n in REFS:
        return policy(n, s, f, sha)
    if digest(f) != sha:
        raise ValueError("Invalid checkpoint")
    return PPO.load(f, device="cpu"), None, None


@torch.inference_mode()
def fly(job, f, sha):
    panel, d, seed, change, km, n, s = job
    model, strategy, arm = load(n, s, f, sha)
    env, ctx = (
        (legacy(*d.split("-")), None) if change == "legacy" else regional(d, seed, km, change)
    )
    if n in BASE:
        view = FlightView(env, strategy, arm, ctx)
    elif n in REFS:
        view = StrategicView(env, ctx)
    else:
        view = Direct(env, n, ctx)
    if panel in TESTS:
        disturb(view, seed, panel)
    audit = study.AuditedFlight(view, zero_reward=True)
    obs, _ = audit.reset(seed=seed)
    sky = identity(env) if km else audit.fp
    turns = Turns()
    trace = []
    while True:
        tick = env.step_count
        if tick % view.cadence == 0:
            action, _ = model.predict(obs, deterministic=True)
        a = env.state
        if panel in ("primary", "legacy", "joint", "recheck") and tick % 5 == 0:
            trace.append((a.x, a.y, a.alt, a.bank, a.airspeed))
        obs, _, term, trunc, info = audit.step(action)
        turns.update(env, a, None)
        if term or trunc:
            break
    result = info["audit"]
    assert result["energy_error"] < 1e-6 and (not km or abs(result["km"] - km) < 1e-6)
    if trace:
        np.savez_compressed(trace_path(job), trace=np.float32(trace), route=audit.waypoints)
    audit.close()
    return dict(
        zip(KEYS, job, strict=True),
        condition=f"{d}-{change}-{km}",
        sky=sky,
        finish=int(result["outcome"] == "finished"),
        turn_s=turns.stats()["turn_s"],
        flat_s=turns.flat,
        turn_gain=turns.net,
        **result,
    )


def run(stages, workers):
    (OUT / "traces").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for stage in stages:
            tasks = list(jobs(stage))
            assert len(tasks) == len(set(tasks)) > 0
            frozen = freeze(stage, tasks)
            folder = OUT / stage
            folder.mkdir(exist_ok=True)
            done = []
            pending = {}
            for j in tasks:
                f = folder / ("-".join(map(str, j)) + ".json")
                if f.exists():
                    done.append(json.loads(f.read_text()))
                else:
                    pending[pool.submit(fly, j, *frozen[j[-2:]])] = f
            print(stage, len(pending), "pending", flush=True)
            for future in as_completed(pending):
                row = future.result()
                tmp = pending[future].with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(pending[future])
                done.append(row)
                if len(done) % 300 == 0:
                    print(stage, len(done), flush=True)
            df = pd.DataFrame(done).sort_values(KEYS)
            assert df.groupby(["panel", "seed"]).fingerprint.nunique().eq(1).all()
            df.to_csv(DOC / f"{stage}.csv", index=False)
            if stage == "controls":
                (DOC / "perturbations.json").write_text(
                    json.dumps(
                        {str(i): perturbation(int(i)) for i in sorted(df.seed.unique())}, indent=2
                    )
                    + "\n"
                )
            print(
                stage,
                df.groupby(["panel", "name"])[["finish", "safe"]].sum().to_string(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stages, args.workers)
