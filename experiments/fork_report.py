"""Rebuild the held-out counterfactual and flight-level scorecards."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fork_eval import MODELS, check, freeze, selection
from fork_flights import OPTIONS, OUT, PACKAGE, REPORT, courses, digest, study
from fork_train import RECIPES, SEEDS, STEPS, choose, dataset, predict_value
from reserve_report import compare, decision, summarize
from reserve_train import SEEDS as REFERENCE_SEEDS


def compare_flights(df, label, draws=6000):
    # The previous analysis indexes the three resampling strata by its old
    # seed IDs. Relabel a local copy by position to preserve the frozen analysis.
    assert set(df.train_seed) == {0, *SEEDS} and len(SEEDS) == len(REFERENCE_SEEDS)
    strata = dict(zip(SEEDS, REFERENCE_SEEDS, strict=True))
    indexed = df.assign(train_seed=df.train_seed.replace(strata))
    return compare(indexed, label, draws=draws, arms=RECIPES)


def diagnosis():
    df = pd.read_csv(REPORT / "probe.csv")
    ids, short, long, x, *_ = dataset("probe")
    assert len(ids) == df.seed.nunique() and len(df) == len(ids) * len(OPTIONS)
    assert df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert (df.task_seconds == df.tick + df.end_s).all()
    mat = df.set_index(["seed", "tick", "option"]).sort_index()

    def matrix(field):
        return mat[field].unstack().loc[ids, list(OPTIONS)].to_numpy()

    cost = matrix("cost")
    finish = matrix("finish")
    reserve = matrix("reserve")
    predictions = []
    for seed in SEEDS:
        folder = OUT / f"value-{seed}"
        assert json.loads((folder / "run.json").read_text())["teacher"] == digest(
            folder / "teacher.pt"
        )
        w = torch.load(folder / "teacher.pt", map_location="cpu", weights_only=True)
        predictions.append(predict_value(w, x[:, 0, 0]))
    choices = {k: np.full(len(ids), j) for j, k in enumerate(OPTIONS)}
    choices.update(
        short=choose(short),
        long=choose(long),
        learned=choose(np.mean(predictions, axis=0)),
        hindsight=cost.argmin(axis=1),
    )
    rows = []
    by_case = ids.to_frame(index=False)
    by_case["possible_finishes"] = finish.sum(1)
    by_case["possible_reserves"] = reserve.sum(1)
    for name, k in choices.items():
        i = np.arange(len(ids))
        by_case[name] = np.array(OPTIONS)[k]
        rows.append(
            dict(
                rule=name,
                cases=len(ids),
                changed=int((k != 0).sum()),
                finishes=int(finish[i, k].sum()),
                reserve=int(reserve[i, k].sum()),
                saved=int((finish[i, k] > finish[:, 0]).sum()),
                lost=int((finish[i, k] < finish[:, 0]).sum()),
                improved=int((cost[i, k] < cost[:, 0]).sum()),
                worse=int((cost[i, k] > cost[:, 0]).sum()),
                cost=cost[i, k].mean(),
                delta_480=(long[i, k] - long[:, 0]).mean(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print(
        "Changed label",
        sum(by_case.short != by_case.long),
        "split",
        sum(by_case.possible_finishes.between(1, 4)),
    )
    by_case.to_csv(REPORT / "probe-choices.csv", index=False)
    table.to_csv(REPORT / "probe-summary.csv", index=False)
    train = pd.read_csv(REPORT / "teach.csv")
    frame = train[train.option == "normal"].copy()
    for h, name in [(120, "short"), (480, "long")]:
        scores = train.pivot(index=["seed", "tick"], columns="option", values=f"value_{h}")[
            list(OPTIONS)
        ]
        assert frame.set_index(["seed", "tick"]).index.equals(scores.index)
        frame[name] = np.array(OPTIONS)[choose(scores.to_numpy())]
    frame["band"] = pd.cut(
        frame.altitude, [-np.inf, 550, 900, np.inf], right=False, labels=["low", "middle", "high"]
    )
    frame["disagree"] = frame.short != frame.long
    frame.groupby(["panel", "band"], observed=True).agg(
        decisions=("seed", "size"),
        courses=("seed", "nunique"),
        disagree=("disagree", "sum"),
        climb=("climb", "mean"),
    ).to_csv(REPORT / "encounters.csv")


def manifest():
    paths = [p for p in REPORT.iterdir() if p.is_file() and p.name != "manifest.json"]
    here = Path(__file__).parent
    paths.extend(here.glob("fork_*.py"))
    for name in (
        "reserve_train",
        "reserve_eval",
        "reserve_report",
        "thermal_eval",
        "thermal_departures",
        "thermal_skills",
        "full_pilot_train",
        "autonomous",
        "pilot_panel",
        "pilot_inputs",
        "flight_eval",
        "phase_study",
        "speed_eval",
        "thermal_visuals",
        "roll_replays",
        "autonomous_replays",
        "fc_instruments",
    ):
        paths.append(here / f"{name}.py")
    paths.extend([PACKAGE / "model.zip", PACKAGE / "run.json"])
    m = study.manifest()
    m["hashes"].update({p.relative_to(study.ROOT).as_posix(): digest(p) for p in sorted(paths)})
    data = {key: m[key] for key in ("runtime", "device", "threads", "hashes")}
    data["launches"] = {stage: courses(stage) for stage in ("teach", "probe", "validation", "test")}
    (REPORT / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")


def score():
    valid = pd.read_csv(REPORT / "validation.csv")
    df = pd.read_csv(REPORT / "test.csv")
    check(valid, "validation")
    check(df, "test")
    pick = json.loads((REPORT / "selection.json").read_text())
    assert pick == {**freeze(), **selection(valid)}
    logs = []
    for arm, seed in MODELS[1:]:
        r = json.loads((OUT / f"{arm}-{seed}" / "run.json").read_text())
        assert r["settings"]["steps"] == STEPS
        logs.append(
            dict(
                arm=arm,
                train_seed=seed,
                steps=STEPS,
                sha256=r["sha256"],
                teacher=r.get("teacher", ""),
                episodes=r["episodes"],
                **r["exposure"],
            )
        )
    pd.DataFrame(logs).to_csv(REPORT / "training.csv", index=False)
    for name, table, keys in [
        ("validation-summary", valid, ["arm"]),
        ("overall", df, ["arm"]),
        ("per-seed", df, ["arm", "train_seed"]),
        ("panels", df, ["panel", "arm"]),
        ("conditions", df, ["panel", "condition", "arm"]),
    ]:
        summarize(table, keys).to_csv(REPORT / f"{name}.csv", index=False)
    pairs = [
        row for label, g in [("all", df), *df.groupby("panel")] for row in compare_flights(g, label)
    ]
    pd.DataFrame(pairs).to_csv(REPORT / "pairs.csv", index=False)
    result = decision(df, pick, pairs)
    print(result)
    (REPORT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()
    study.B.one_thread()
    diagnosis()
    if not args.diagnostic_only:
        score()
        manifest()
