"""Compute paired, seed-level scores. Never pool different checkpoints as independent days."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest
from day_train import METHODS, SEEDS
from day_world import OUT, REPORT, study
from overnight.efficiency import shared_efficiency


def read(name):
    return pd.read_csv(REPORT / (name + ".csv"))


def panel(split):
    pilots = read(split)
    controls = read("controls")
    controls = controls[
        (controls.split == split) & (controls.hour == 18) & (controls.arm != "spread")
    ]
    data = pd.concat([controls, pilots], ignore_index=True)
    assert data.groupby(["condition", "seed"]).fingerprint.nunique().eq(1).all()
    assert data.groupby(["seed"]).sky.nunique().eq(1).all()
    return data


def compare(label, data):
    base = data[data.arm == "auto"].sort_values(["condition", "seed"])
    for (a, s), subset in data.groupby(["arm", "train_seed"]):
        group = subset.sort_values(["condition", "seed"])
        paired = shared_efficiency(base.to_dict("records"), group.to_dict("records"))
        delta = group.finish.to_numpy() - base.finish.to_numpy()
        assert len(group) == len(base)
        assert group.energy_error.max() < 1e-6
        assert ((group.finish == 1) == (group.outcome == "finished")).all()
        assert ((group.safe == 1) == ((group.finish == 1) & (group.min_alt >= 300))).all()
        yield dict(
            panel=label,
            arm=a,
            train_seed=s,
            n=len(group),
            finish=group.finish.sum(),
            reserve=group.safe.sum(),
            floor=(group.outcome == "landed_out").sum(),
            timeout=(group.outcome == "timeout").sum(),
            wins=(delta == 1).sum(),
            losses=(delta == -1).sum(),
            cost=group.score_time.mean(),
            low_seconds=group.low_s.mean(),
            bank_deg_per_s=np.degrees(group.bank_travel / group.seconds).mean(),
            **paired,
        )


def summary():
    training = json.loads((REPORT / "training.json").read_text())
    assert len(training["runs"]) == len(SEEDS) * len(METHODS)
    for r in training["runs"]:
        file = OUT / f"{r['arm']}-{r['train_seed']}.zip"
        assert digest(file) == r["sha256"]
    assert read("recheck").reproduced.sum() == 384
    main = panel("test")
    extra = read("transfer")
    compact = extra.condition == "compact-60"
    outcomes = dict(
        validation=panel("validation"), test=main, legacy=extra[~compact], compact=extra[compact]
    )
    scores = pd.DataFrame(r for k, x in outcomes.items() for r in compare(k, x))
    scores.to_csv(REPORT / "paired.csv", index=False)
    means = scores.groupby(["panel", "arm"])[
        [
            "n",
            "finish",
            "reserve",
            "floor",
            "timeout",
            "wins",
            "losses",
            "common_finishes",
            "course_speed_delta_kmh",
            "circling_min_delta",
            "bank_deg_per_s",
            "cost",
        ]
    ].mean()
    means.to_csv(REPORT / "means.csv")
    print(means.loc["test"].round(2).to_string())
    print(means.loc["legacy"][["finish", "reserve", "floor", "timeout"]])
    # Successful paths are witnesses. Shared failures say nothing about impossibility.
    pts = main.pivot(index=["seed", "distance"], columns=["arm", "train_seed"], values="finish")
    w = pts[["auto", "oracle"]].copy()
    w.columns = ["auto", "oracle"]
    w["learned"] = pts[list(METHODS)].max(axis=1)
    w["witness"] = w.max(axis=1)
    w.to_csv(REPORT / "witnesses.csv")
    print(w.groupby("distance").sum())
    print(w[w.auto == 0].groupby("distance").sum())
    print(
        main[main.arm == "auto"]
        .groupby(["distance", "finish"])[
            ["encounters", "missed", "no_gain", "gained", "low_exits", "last_leg"]
        ]
        .sum()
    )
    fields = [
        "finish",
        "safe",
        "encounters",
        "missed",
        "no_gain",
        "gained",
        "low_exits",
        "last_leg",
    ]
    main.groupby(["day", "arm", "train_seed", "distance"])[fields].sum().to_csv(
        REPORT / "by-day.csv"
    )
    docs = [f for f in REPORT.iterdir() if f.name not in ("manifest.json", "README.md")]
    scripts = list(Path(__file__).parent.glob("day_*.py"))
    manifest = {f.relative_to(study.ROOT).as_posix(): digest(f) for f in sorted(docs + scripts)}
    (REPORT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    summary()
