"""Disjoint selection, matched flight tests, condition sweep and gallery pool."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from autonomous import CONFIG, digest, frozen, make_vec, spec, study
from energy_control import Planner
from flight_eval import PANELS
from full_pilot_train import ARMS, ROOT, SEED
from overnight.efficiency import shared_efficiency
from overnight.uncertainty import paired_completion_uncertainty

REPORT = study.ROOT / "docs/full-pilot"
PACKAGE = study.ROOT / "models/autonomous_pilot"
REFERENCES = ("unassisted", "panel-parent", "completion", "route")
GALLERY = [
    ("density-05", "Sparse sky", "test:dens_0.5", "changing"),
    ("density-1", "Moderate density", "test:dens_1", "changing"),
    ("density-2", "Dense sky", "test:dens_2", "changing"),
    ("realistic-sky", "Realistic sky", "test:boss", "changing"),
    ("long-course", "Long out-and-return", "test:km_200", "changing"),
    ("wind", "4 m/s surface wind", "test:wind_4", "changing"),
    ("turnpoints", "Multi-turnpoint course", "night:many", "shifted"),
    ("thermal-streets", "Thermal streets", "night:ordinary", "streets"),
    ("measured-wind", "Measured Tampa winds", "night:ordinary", "sonde_test"),
]


def starts(stage):
    if stage in ("select", "test"):
        base, n = (131110000, 3) if stage == "select" else (133110000, 10)
        return [
            (panel, family, levels[family], panel, seed)
            for i, (panel, (_, levels)) in enumerate(PANELS.items())
            for family, seed, _ in study.launches(base + 1000000 * i, n, levels)
        ]
    if stage == "gallery":
        return [
            (stage, slug, level, sky, 136110000 + 10000 * j + i)
            for j, (slug, _, level, sky) in enumerate(GALLERY)
            for i in range(30)
        ]
    if stage == "sweep":
        # The pilot adapter requires delayed sensed gross lift and altitude. The legacy
        # reference sky bypasses both, so use changing weather on its task geometries.
        return [
            (panel, label, level, "changing" if sky == "reference" else sky, seed)
            for panel in (
                "core",
                "stress",
                "general",
                "streets",
                "soundings",
                "polar",
                "null",
                "familiar",
            )
            for label, level, sky, seed, _ in study.B.launches(panel)
        ] + [
            # Same aircraft-response seeds, with the energy budget active in both arms.
            (
                "response-2.0" if mode == "standard" else "response-0.8",
                label,
                level,
                "changing",
                seed,
            )
            for label, level, _, seed, mode in study.B.launches("aircraft")
        ]
    raise ValueError(stage)


@lru_cache
def pilot(name):
    if name == "panel-parent":
        return study.policy("unassisted")[0], spec("none", SEED, 0, True, False)
    return frozen(PACKAGE if name == "autonomous" else ROOT / name)


def direct_action(model, obs, name):
    if name == "panel-parent":
        obs = obs.reshape(1, 8, -1)[:, :, :63].reshape(1, -1)
    return model.predict(obs, deterministic=True)[0]


@torch.inference_mode()
def simulate(name, level, sky, seed, observer=None, acceleration=None):
    model, settings = pilot(name)
    vec = make_vec(settings, level, sky)
    raw = vec.venv.venv
    if acceleration is not None:
        raw.envs[0].unwrapped.glider.acceleration_override = acceleration
    if observer is not None:
        raw.envs[0] = observer(raw.envs[0])
    try:
        vec.seed(seed)
        obs = vec.reset()
        while True:
            cmd = direct_action(model, obs, name)
            obs, _, done, (info,) = vec.step(cmd)
            if done[0]:
                return info["audit"]
    finally:
        vec.close()


def worker(job):
    stage, name, case = job
    panel, condition, level, sky, seed = case
    file = ROOT / stage / f"{name}-{panel}-{sky}-{seed}.json"
    if file.exists():
        cached = json.loads(file.read_text())
        if (
            cached["panel"],
            cached["condition"],
            cached["level"],
            cached["sky"],
            cached["seed"],
        ) != case or cached["agent"] != name:
            raise ValueError(f"Wrong cached flight in {file}")
        return cached
    if name in ("unassisted", "completion"):
        model, cfg, mode = study.policy(name)
        (result,) = study.replay(model, cfg, (condition, level, sky, [seed]), mode, True)
        del result["condition"], result["seed"]
    elif name == "route":
        sample = study.run.level_cfg(level)["task_sampler"](np.random.default_rng(seed))
        n = len(sample["turnpoints"])
        result = study.flight(
            (condition, seed, n, "completion", "route", ROOT / stage, False),
            Planner,
            sky,
            {condition: level},
        )
        for k in ("seed", "family", "arm", "agent"):
            del result[k]
    else:
        accel = float(panel.split("-")[1]) if panel.startswith("response-") else None
        result = simulate(name, level, sky, seed, acceleration=accel)
    row = dict(
        panel=panel, condition=condition, level=level, sky=sky, seed=seed, agent=name, **result
    )
    file.write_text(json.dumps(row))
    return row


def execute(stage, names, workers):
    (ROOT / stage).mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name in ARMS or name == "autonomous":
            package = PACKAGE if name == "autonomous" else ROOT / name
            sha = digest(package / "model.zip")
            marker = ROOT / stage / f"{name}.sha256"
            if marker.exists() and marker.read_text() != sha:
                raise ValueError("Checkpoint changed. Use an empty stage directory.")
            marker.write_text(sha)
    jobs = [(stage, a, c) for c in starts(stage) for a in names]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for fut in as_completed([pool.submit(worker, j) for j in jobs]):
            rows.append(fut.result())
            if len(rows) % 50 == 0:
                print(stage, len(rows), len(jobs), flush=True)
    df = pd.DataFrame(rows).sort_values(["panel", "condition", "seed", "agent"])
    assert len(df) == len(jobs) and not df.duplicated(["panel", "condition", "seed", "agent"]).any()
    assert df.groupby(["panel", "condition", "seed"]).fingerprint.nunique().max() == 1
    assert df.energy_error.notna().all() and df.energy_error.max() < 1e-6
    return df


def save(stage, df):
    df.to_csv(REPORT / f"{stage}.csv", index=False)
    records = []
    for (panel, name), h in df.groupby(["panel", "agent"]):
        records.append(dict(panel=panel, agent=name, **study.B.totals(h.to_dict("records"))))
    summary = pd.DataFrame(records)
    summary.to_csv(REPORT / f"{stage}-summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def select(df):
    # Primary rank is all-start deadline cost. A landout or a timeout costs the full clock.
    rank = (
        df.groupby("agent")
        .agg(cost=("score_time", "mean"), reserve=("safe", "sum"))
        .sort_values(["cost", "reserve"], ascending=[True, False])
    )
    print(rank, flush=True)
    name = rank.index[0]
    PACKAGE.mkdir(exist_ok=True)
    for filename in ("model.zip", "run.json"):
        path = PACKAGE / filename
        src = ROOT / name / filename
        if path.exists() and digest(src) != digest(path):
            raise ValueError("Frozen package differs")
        shutil.copyfile(src, path)
    records = {a: json.loads((ROOT / a / "run.json").read_text()) for a in ARMS}
    assert all(digest(ROOT / a / "model.zip") == records[a]["sha256"] for a in ARMS)
    selection = dict(
        selected=name,
        rule="lowest validation deadline cost, then most reserve finishes",
        candidates=records,
        launch_config=digest(CONFIG),
    )
    (REPORT / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


def compare(df):
    records = []
    for label, h in [("all", df), *df.groupby("panel")]:
        candidate = h[h.agent == "autonomous"].to_dict("records")
        for ref in REFERENCES:
            base = h[h.agent == ref].to_dict("records")
            assert len(base) == len(candidate)
            records.append(
                dict(
                    panel=label,
                    reference=ref,
                    **shared_efficiency(base, candidate),
                    **paired_completion_uncertainty(base, candidate),
                )
            )
    (REPORT / "pairs.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["references", "select", "test", "gallery", "sweep", "fly"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=139110000)
    p.add_argument("--level", default="night:ordinary")
    p.add_argument(
        "--sky",
        choices=["changing", "shifted", "streets", "polar", "sonde_test"],
        default="changing",
    )
    args = p.parse_args()
    stage = args.stage
    if stage == "fly":
        study.B.one_thread()
        print(json.dumps(simulate("autonomous", args.level, args.sky, args.seed), indent=2))
        return
    if stage == "references":
        execute("test", REFERENCES, args.workers)
        return
    names = list(ARMS) if stage == "select" else ["autonomous"]
    if stage == "test":
        names += list(REFERENCES)
    df = execute(stage, names, args.workers)
    save(stage, df)
    if stage == "select":
        select(df)
    if stage == "test":
        compare(df)


if __name__ == "__main__":
    main()
