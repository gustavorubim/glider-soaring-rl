"""Freeze predictions study checkpoints before same-course physical evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cockpit_stress import MODES
from cockpit_train import PACKAGE, PARENT, digest, frozen, make_vec, study
from predict_data import OUT, REPORT, launches
from predict_train import JOBS, check
from reserve_eval import diagnose
from thermal_eval import Recorder, selection

MODELS = [("baseline", 0), *JOBS]


@lru_cache(maxsize=16)
def pilot(arm, seed):
    if arm != "baseline":
        check(arm, seed)
    return frozen(PACKAGE if arm == "baseline" else OUT / f"{arm}-{seed}")[0]


def freeze():
    hashes = {"baseline": study.B.file_hash(PACKAGE / "model.zip")}
    assert hashes["baseline"] == PARENT["sha256"]
    for a, s in JOBS:
        r = check(a, s)
        hashes[f"{a}-{s}"] = r["sha256"]
        hashes[f"{a}-{s}-head"] = r["head"]
    return dict(
        weights=hashes,
        scorer=digest(Path(__file__)),
        protocol=digest(REPORT / "protocol.md"),
        simulator=study.manifest()["hashes"],
        audit=digest(Path(__file__).with_name("reserve_eval.py")),
    )


def action(model, x, verify=False):
    pi = model.policy
    # This study uses the deterministic mean of an unsquashed Gaussian.
    u = pi.action_net(pi.mlp_extractor.policy_net(torch.from_numpy(x))).clamp(-1, 1).numpy()
    if verify:
        np.testing.assert_array_equal(u, model.predict(x, deterministic=True)[0])
    return u


@torch.inference_mode()
def fly(arm, s, case, mode="normal", details=None):
    sky, family, level, seed, points = case
    model = pilot(arm, s)
    vec = make_vec("baseline" if arm == "baseline" else "visual", level, sky)
    raw = vec.venv.venv
    panel = raw.envs[0].env
    feed = panel.pipeline if arm != "baseline" else None
    if feed:
        feed.override = MODES[mode]
    rec = Recorder(raw.envs[0])
    raw.envs[0] = rec
    seconds = indicated = eligible = 0
    error = speed = 0.0
    try:
        vec.seed(seed)
        x = vec.reset()
        while True:
            u = action(model, x, seconds % 1024 == 0 or details is not None)
            if feed:
                d = feed.box.display
                a = panel.frame.panel
                indicated += int(d["mc"] is not None)
                if abs(a.bank) < 0.175 and d["stf"] is not None:
                    eligible += 1
                    error += abs(d["stf"] - a.tas)
                    speed += a.tas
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
                            *u[0],
                        ]
                    )
            x, _, done, info = vec.step(u)
            seconds += 1
            if done[0]:
                break
        r = info[0]["audit"]
        z, wp = rec.completed
        assert len(wp) == points + 2 and len(z) == seconds + 1 and seconds == r["seconds"]
        straight = np.abs(z[1:, 4]) < 0.175
        row = dict(
            arm=arm,
            train_seed=s,
            panel=sky,
            condition=family,
            level=level,
            seed=seed,
            finish=int(r["outcome"] == "finished"),
            mode=mode,
            mc_seconds=indicated,
            target_s=eligible,
            error_sum=float(error),
            sensed_sum=float(speed),
            cruise_s=int(straight.sum()),
            cruise_sum=float(z[1:, 3][straight].sum()),
            **r,
            **diagnose(z),
        )
        assert r["energy_error"] < 1e-6 and row["circled"] == r["circle_s"]
        return row, z, wp
    finally:
        vec.close()


def score(job):
    stage, a, s, c, m = job
    file = OUT / stage / f"{a}-{s}-{c[3]}-{m}.json"
    if file.exists():
        return json.loads(file.read_text())
    row, _, _ = fly(a, s, c, m)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(file)
    return row


def plans(stage, choice):
    if stage == "stress":
        models = choice["representatives"].items()
        modes = tuple(MODES)
    else:
        models = MODELS
        modes = ("normal",)
    return [(stage, a, s, c, m) for c in launches(stage) for a, s in models for m in modes]


def verify(df, jobs):
    keys = ["arm", "train_seed", "panel", "condition", "level", "seed", "mode"]
    expected = {(a, s, *c[:4], m) for _, a, s, c, m in jobs}
    assert len(df) == len(expected) and set(df[keys].itertuples(index=False, name=None)) == expected
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    for _, g in df.groupby(["arm", "train_seed", "mode"]):
        totals = study.B.totals(g.to_dict("records"))
        assert totals["finishes"] == g.finish.sum() and totals["reserve_finishes"] == g.safe.sum()
        assert totals["finishes"] + totals["landouts"] + totals["timeouts"] == len(g)
    assert df.energy_error.lt(1e-6).all() and df.circled.eq(df.circle_s).all()
    finished = df.outcome.eq("finished")
    assert df.finish.eq(finished).all() and df.safe.eq(finished & df.min_alt.ge(300)).all()
    assert df.points[finished].eq(df.n_points[finished]).all()
    assert (
        df.score_time[~finished].eq(1).all() and df.mc_seconds[df["mode"] == "missing"].eq(0).all()
    )


def execute(stage, pool):
    lock = freeze()
    choice = REPORT / "selection.json"
    pick = None
    if stage != "validation":
        pick = json.loads(choice.read_text())
        assert pick == {**lock, **selection(pd.read_csv(REPORT / "validation.csv"))}
    path = OUT / stage
    path.mkdir(exist_ok=True)
    stamp = path / "lock"
    if stamp.exists() and json.loads(stamp.read_text()) != lock:
        raise ValueError("Frozen inputs changed")
    stamp.write_text(json.dumps(lock))
    jobs = plans(stage, pick)
    rows = []
    for f in as_completed([pool.submit(score, j) for j in jobs]):
        rows.append(f.result())
        if len(rows) % 120 == 0:
            print(stage, len(rows), len(jobs), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "arm", "train_seed", "mode"])
    verify(df, jobs)
    df.to_csv(REPORT / f"{stage}.csv", index=False)
    print(stage, df.groupby("arm")[["finish", "safe", "score_time"]].mean().to_string(), flush=True)
    if stage == "validation":
        pick = selection(df)
        print(pick, flush=True)
        choice.write_text(json.dumps({**lock, **pick}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--stages", nargs="+", default=["validation", "test", "stress"])
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        for stage in args.stages:
            execute(stage, pool)
