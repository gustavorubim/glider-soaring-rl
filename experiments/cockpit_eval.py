"""Matched, autonomous full flights with frozen checkpoints and sensor configurations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from autonomous import frozen
from cockpit import ARMS
from cockpit_train import (
    OUT,
    PACKAGE,
    PARENT,
    RECIPES,
    REPORT,
    SEEDS,
    config,
    digest,
    make_vec,
    study,
)
from flight_eval import PANELS
from reserve_eval import diagnose
from thermal_eval import Recorder
from thermal_eval import selection as rank


def launches(stage):
    base, n = {"validation": (172110000, 3), "test": (174110000, 10), "stress": (176110000, 1)}[
        stage
    ]
    return [
        (sky, family, levels[family], seed, points)
        for j, (sky, (_, levels)) in enumerate(PANELS.items())
        for family, seed, points in study.launches(base + j * 1000000, n, levels)
    ]


def selection(df):
    result = rank(df)
    result["nominee"] = rank(df[df.arm != "m0"])["nominee"]
    return result


MODELS = [("baseline", 0)] + [(arm, s) for arm in RECIPES for s in SEEDS]


@lru_cache(maxsize=len(MODELS))
def policy(arm, s):
    folder = PACKAGE if arm == "baseline" else OUT / f"{arm}-{s}"
    model, settings = frozen(folder)
    if arm != "baseline" and settings != config(arm, s):
        raise ValueError("Wrong continuation")
    return model


@torch.inference_mode()
def fly(arm, s, case, override=None, details=None):
    panel, family, level, seed, n = case
    model = policy(arm, s)
    vec = make_vec(arm, level, panel)
    raw = vec.venv.venv
    panel_env = raw.envs[0].env
    feed = panel_env.pipeline if arm in ARMS else None
    if feed:
        feed.override = override
    measured = cruise_valid = 0
    track_error = target_sum = 0.0
    recorder = Recorder(raw.envs[0])
    raw.envs[0] = recorder
    try:
        vec.seed(seed)
        obs = vec.reset()
        while True:
            action = model.predict(obs, deterministic=True)[0]
            if feed:
                d = feed.box.display
                a = panel_env.frame.panel
                measured += int(d["mc"] is not None)
                if d["stf"] is not None and abs(a.bank) < 0.175:
                    cruise_valid += 1
                    target_sum += d["stf"]
                    track_error += abs(a.tas - d["stf"])
                if details is not None:
                    details.append(
                        [
                            a.tick,
                            a.tas,
                            a.bank,
                            d["mc"],
                            d["stf"],
                            d["near"],
                            d["finish"],
                            d["mean"],
                            d["sd"],
                            *action[0],
                        ]
                    )
            obs, _, done, (info,) = vec.step(action)
            if done[0]:
                break
        audit = info["audit"]
        log, wp = recorder.completed
        stats = diagnose(log)
        assert len(wp) == n + 2 and len(log) == audit["seconds"] + 1
        assert stats["circled"] == audit["circle_s"] and audit["energy_error"] < 1e-6
        row = dict(
            arm=arm,
            train_seed=s,
            panel=panel,
            condition=family,
            level=level,
            seed=seed,
            finish=int(audit["outcome"] == "finished"),
            **audit,
            **stats,
        )
        row.update(
            mc_seconds=measured,
            cruise_targets=cruise_valid,
            target_sum=float(target_sum),
            error_sum=float(track_error),
            cruise_s=int((np.abs(log[1:, 4]) < 0.175).sum()),
            cruise_tas_sum=float(log[1:, 3][np.abs(log[1:, 4]) < 0.175].sum()),
        )
        return row, log, wp
    finally:
        vec.close()


def worker(job):
    stage, arm, s, c = job
    file = OUT / stage / f"{arm}-{s}-{c[3]}.json"
    if file.exists():
        row = json.loads(file.read_text())
        if tuple(row[k] for k in ("arm", "train_seed", "panel", "condition", "level", "seed")) != (
            arm,
            s,
            *c[:4],
        ):
            raise ValueError(f"Mismatched cache at {file}")
    else:
        row, _, _ = fly(arm, s, c)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(row))
        tmp.replace(file)
    return row


def freeze():
    models = {"baseline": digest(PACKAGE / "model.zip")}
    assert models["baseline"] == PARENT["sha256"]
    for arm, s in MODELS[1:]:
        folder = OUT / f"{arm}-{s}"
        record = json.loads((folder / "run.json").read_text())
        assert record["settings"] == config(arm, s)
        assert record["sha256"] == digest(folder / "model.zip")
        models[folder.name] = record["sha256"]
    return dict(
        weights=models,
        audit=digest(Path(__file__).with_name("reserve_eval.py")),
        scorer=digest(Path(__file__)),
        protocol=digest(REPORT / "protocol.md"),
    )


def check(df, stage):
    keys = ["arm", "train_seed", "panel", "condition", "level", "seed"]
    expected = {(a, s, *c[:4]) for a, s in MODELS for c in launches(stage)}
    assert len(df) == len(expected) and set(df[keys].itertuples(index=False, name=None)) == expected
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert df.energy_error.lt(1e-6).all() and df.circled.eq(df.circle_s).all()
    finished = df.outcome.eq("finished")
    assert df.finish.eq(finished).all() and df.safe.eq(finished & df.min_alt.ge(300)).all()
    assert df.points[finished].eq(df.n_points[finished]).all()
    assert df.score_time[~finished].eq(1).all()


def execute(stage, workers):
    lock = freeze()
    path = OUT / stage
    path.mkdir(exist_ok=True)
    stamp = path / "lock"
    if stamp.exists() and json.loads(stamp.read_text()) != lock:
        raise ValueError("Changed inputs. Use a clean study directory.")
    choice = REPORT / "selection.json"
    if stage == "test":
        assert json.loads(choice.read_text()) == {
            **lock,
            **selection(pd.read_csv(REPORT / "validation.csv")),
        }
    stamp.write_text(json.dumps(lock))
    jobs = [(stage, a, s, c) for c in launches(stage) for a, s in MODELS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for f in as_completed([pool.submit(worker, j) for j in jobs]):
            rows.append(f.result())
            if len(rows) % 200 == 0:
                print(stage, len(rows), len(jobs), flush=True)
    df = pd.DataFrame(rows).sort_values(["panel", "condition", "seed", "arm", "train_seed"])
    check(df, stage)
    df.to_csv(REPORT / f"{stage}.csv", index=False)
    print(df.groupby("arm")[["finish", "safe", "score_time"]].mean(), flush=True)
    if stage == "validation":
        result = selection(df)
        print(result, flush=True)
        choice.write_text(json.dumps({**lock, **result}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validation", "test", "both"])
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    for stage in ["validation", "test"] if args.stage == "both" else [args.stage]:
        execute(stage, args.workers)
