"""Rebuild the scorecard, verify all replays and freeze the reproducibility manifest."""

import json
import platform
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import PIL
import stable_baselines3
import torch
from autonomous_replays import OUT, choose
from full_pilot_bench import ARMS, PACKAGE, REFERENCES, REPORT, digest, starts, study
from PIL import Image


def check_table(stage, names):
    df = pd.read_csv(REPORT / f"{stage}.csv")
    actual = set(
        df[["panel", "condition", "level", "sky", "seed", "agent"]].itertuples(
            index=False, name=None
        )
    )
    assert actual == {(*case, name) for case in starts(stage) for name in names}
    assert len(df) == len(actual)
    assert df.groupby(["panel", "condition", "seed"]).fingerprint.nunique().max() == 1
    finished = df.outcome == "finished"
    assert (df.safe == (finished & (df.min_alt >= 300)).astype(int)).all()
    assert (df.points[finished] == df.n_points[finished]).all()
    assert (df.seconds[finished] <= df.limit[finished]).all()
    assert (df.score_time[~finished] == 1).all()
    assert df.energy_error.notna().all() and df.energy_error.max() < 1e-6
    return df


def check_gallery(df):
    cases = json.loads((OUT / "cases.json").read_text())
    assert cases["model_sha256"] == digest(PACKAGE / "model.zip")
    assert cases["gallery_sha256"] == digest(REPORT / "gallery.csv")
    assert len(cases["cases"]) == df.condition.nunique() == 9
    for item in cases["cases"]:
        name = item["gif"]
        rows = df[df.condition == Path(name).stem]
        row = choose(rows)
        assert row.seed == item["seed"] and row.fingerprint == item["audit"]["fingerprint"]
        assert row.seconds == item["audit"]["seconds"] and row.outcome == item["audit"]["outcome"]
        assert digest(OUT / name) == item["sha256"]
        with Image.open(OUT / name) as img:
            assert img.info["loop"] == 0 and img.n_frames == item["frames"]
            for i in range(img.n_frames):
                img.seek(i)
                img.load()


def summarize(df, keys):
    rows = []
    for key, g in df.groupby(keys, sort=False):
        good = g[g.outcome == "finished"]
        rows.append(
            dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
            | study.B.totals(g.to_dict("records"))
            | dict(
                median_min=good.seconds.median() / 60,
                median_speed=(good.km * 3600 / good.seconds).median(),
                median_circle_pct=(100 * good.circle_s / good.seconds).median(),
            )
        )
    return pd.DataFrame(rows)


def main():
    validation = check_table("select", ARMS)
    test = check_table("test", [*REFERENCES, "autonomous"])
    sweep = check_table("sweep", ["autonomous"])
    gallery = check_table("gallery", ["autonomous"])
    check_gallery(gallery)
    assert sweep[sweep.panel == "null"].outcome.ne("finished").all()
    data = json.loads((REPORT / "selection.json").read_text())
    rank = validation.groupby("agent").agg(cost=("score_time", "mean"), reserve=("safe", "sum"))
    winner = rank.sort_values(["cost", "reserve"], ascending=[True, False]).index[0]
    assert data["selected"] == winner and data["candidates"][winner]["sha256"] == digest(
        PACKAGE / "model.zip"
    )
    assert data["candidates"][winner] == json.loads((PACKAGE / "run.json").read_text())
    for name, df, keys in [
        ("conditions", sweep, ["panel", "condition"]),
        ("overall", test, ["agent"]),
        ("validation", validation, ["agent"]),
        ("panels", sweep, ["panel"]),
    ]:
        table = summarize(df, keys)
        table.to_csv(REPORT / f"{name}.csv", index=False, float_format="%.7g")
        if name != "conditions":
            print(table.to_string(index=False))
    files = [
        PACKAGE / "model.zip",
        PACKAGE / "run.json",
        OUT / "cases.json",
        *REPORT.glob("*.csv"),
        REPORT / "pairs.json",
        REPORT / "selection.json",
        *[
            study.ROOT / "experiments" / k
            for k in (
                "full_pilot_train.py",
                "full_pilot_bench.py",
                "full_pilot_report.py",
                "pilot_learning_curve.py",
                "autonomous_replays.py",
                "roll_replays.py",
                "completion_replays.py",
                "pilot_inputs.py",
                "pilot_panel.py",
                "fc_instruments.py",
                "autonomous.py",
                "energy_control.py",
                "phase_bank.py",
                "flight_assist.py",
                "flight_confirm.py",
                "lift_tracker.py",
                "overnight/film.py",
                "overnight/uncertainty.py",
                "overnight/efficiency.py",
                "overnight/panels.py",
            )
        ],
        study.ROOT / "soaring_rl/envs/data/tampa-winds-2026.json",
    ]
    hashes = study.manifest()["hashes"]
    hashes.update({p.relative_to(study.ROOT).as_posix(): digest(p) for p in files})
    metadata = dict(
        selected=winner,
        model_sha256=digest(PACKAGE / "model.zip"),
        hashes=hashes,
        runtime=dict(
            platform=platform.platform(),
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            gym=gymnasium.__version__,
            sb3=stable_baselines3.__version__,
            pillow=PIL.__version__,
            device="cpu",
            threads=1,
        ),
    )
    (REPORT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
