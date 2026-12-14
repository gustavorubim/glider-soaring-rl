"""Recompute decisions offline from the signed score tables, without local policy weights."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest, study
from horizon import DOC, grids, offers, power
from horizon_plan import features, logistic, predict
from horizon_score import BASE, choose, jobs
from horizon_train import ARMS, ROOT
from overnight.efficiency import shared_efficiency
from scipy.special import expit

PANELS = ("validation", "confirm", "test", "deterioration", "legacy")
REF = ("autonomous", "cockpit", "short")


def read(name):
    return pd.read_csv(DOC / f"{name}.csv", dtype={"day": str})


def verify():
    reps = json.loads((DOC / "representatives.json").read_text())
    assert reps == choose(read("validation"))
    lock = json.loads((DOC / "training.json").read_text())
    weights = {f"{r['arm']}-{r['seed']}": r["sha256"] for r in lock["runs"]}
    assert len(weights) == 9
    for n in BASE:
        weights[n + "-0"] = json.loads((ROOT / f"models/{n}_pilot/run.json").read_text())["sha256"]
    fixed = {}
    for panel in ("train", *PANELS, "plans"):
        df = read(panel)
        manifest = json.loads((DOC / f"{panel}.json").read_text())
        for key, h in manifest["inputs"].items():
            assert fixed.setdefault(key, h) == h
        observed = list(
            df[["panel", "day", "seed", "change", "declared", "name", "train_seed"]].itertuples(
                index=False, name=None
            )
        )
        assert len(df) == manifest["jobs"] == len(set(observed))
        assert sorted(observed) == sorted(jobs(panel, reps))
        for n, s in set(zip(df.name, df.train_seed, strict=True)):
            key = f"{n}-{s}"
            assert weights[key] == manifest["weights"][key]
        assert df.energy_error.between(0, 1e-6).all()
        assert df.groupby("seed").sky.nunique().eq(1).all()
        assert df.groupby(["seed", "declared"]).fingerprint.nunique().eq(1).all()
        assert df.outcome.isin(["finished", "landed_out", "timeout"]).all()
        assert (df.finish == (df.outcome == "finished")).all()
        assert (df.safe == ((df.finish == 1) & (df.min_alt >= 300))).all()
    return reps


def scores(panel):
    df = read(panel)
    ref = df[df.name == "autonomous"].sort_values("day")
    for (name, s), g in df.groupby(["name", "train_seed"]):
        g = g.sort_values("day")
        paired = shared_efficiency(ref.to_dict("records"), g.to_dict("records"))
        yield dict(
            panel=panel,
            name=name,
            seed=s,
            **study.B.totals(g.to_dict("records")),
            **paired,
            bank_travel_deg_s=np.degrees(g.bank_travel.sum() / g.seconds.sum()),
            circle_pct=100 * g.circle_s.sum() / g.seconds.sum(),
            credited_km=(g.finish * g.km).sum(),
        )


def paired(df):
    data = []
    for metric in ["finish", "safe"]:
        p = df.pivot_table(index="day", columns="name", values=metric, aggfunc="mean")
        assert not p.isna().any().any()
        rng = np.random.default_rng(416000000)
        ids = rng.integers(len(p), size=(10000, len(p)))
        for n in ARMS:
            for ref in REF:
                delta = (p[n] - p[ref]).to_numpy()
                lo, hi = np.quantile(delta[ids].mean(axis=1), [0.025, 0.975])
                data.append(
                    dict(metric=metric, name=n, reference=ref, delta=delta.mean(), lo=lo, hi=hi)
                )
    return pd.DataFrame(data)


def gates(means, intervals):
    rows = []
    for arm in ("long", "fade"):
        checks = {}
        for panel in ("test", "deterioration", "confirm", "legacy"):
            x = means.loc[panel, ["finishes", "reserve_finishes"]]
            difference = x.loc[arm] - x.loc[list(REF)].max()
            checks[panel] = bool(
                (difference > 0).all() if panel == "test" else (difference >= 0).all()
            )
        bound = intervals[
            (intervals.name == arm)
            & (intervals.reference == "autonomous")
            & (intervals.metric == "finish")
        ]
        checks["positive_interval"] = bool(bound.lo.item() > 0)
        rows.append(dict(name=arm, promote=all(checks.values()), **checks))
    return pd.DataFrame(rows)


def strategy_flights(reps):
    primary = read("test")
    df = pd.concat([primary[primary.name.map(reps) == primary.train_seed], read("plans")])
    assert df.groupby("day").sky.nunique().eq(1).all()
    assert df.groupby(["day", "declared"]).fingerprint.nunique().eq(1).all()
    assert not df.duplicated(["day", "declared", "name"]).any()
    offers_df = read("offers").query("split=='test' and launch==1").set_index("day")
    frames = []
    for strategy in ["fixed", "previous", "regional"]:
        match = (
            df.declared == 60
            if strategy == "fixed"
            else df.declared == df.day.map(offers_df[strategy])
        )
        sel = df.loc[match].copy()
        assert len(sel) == len(offers_df) * len(reps)
        sel["strategy"] = strategy
        frames.append(sel)
    return pd.concat(frames)


def planning(reps):
    df = strategy_flights(reps)
    n = len(read("offers").query("split=='test'"))
    rows = []
    for (name, strategy), g in df.groupby(["name", "strategy"]):
        rows.append(
            dict(
                name=name,
                strategy=strategy,
                offers=n,
                mean_km=g.declared.mean(),
                km_per_offer=(g.finish * g.declared).sum() / n,
                **study.B.totals(g.to_dict("records")),
            )
        )
    results = pd.DataFrame(rows)
    results.to_csv(DOC / "strategies.csv", index=False)
    tests = []
    for n in BASE:
        p = results[results.name == n].set_index("strategy")
        other = p.loc[["fixed", "previous"]]
        row = p.loc["regional"]
        tests.append(
            dict(
                name=n,
                distance=bool(row.km_per_offer > other.km_per_offer.max()),
                reserve=bool(row.reserve_finishes >= other.reserve_finishes.max()),
                floor=bool(row.landouts <= other.landouts.min()),
            )
        )
    checks = pd.DataFrame(tests)
    checks.to_csv(DOC / "planner-gates.csv", index=False)
    print(results[results.name.isin(BASE)].round(2).to_string(index=False))


def prediction_skill():
    # Additional diagnostic. Refit exactly the same flight model on the uncorrected proxy.
    train = read("train")
    model = json.loads((DOC / "model.json").read_text())

    def raw(r):
        grid = grids("forecast")[r.day]
        return features(replace(offers()[r.day][1], km=r.declared), grid, power(grid))

    b = logistic(np.array([raw(r) for r in train.itertuples()]), train.finish.to_numpy())
    scores = []
    for r in read("test").query("name=='autonomous'").itertuples():
        p = replace(offers()[r.day][1], km=60)
        value = predict(p, grids("forecast")[r.day], model)
        for k, prob in [
            ("regional", value["finish_p"]),
            ("raw", expit(raw(r) @ b)),
            ("constant", model["constant"]),
        ]:
            scores.append(
                dict(day=r.day, model=k, actual=r.finish, p=prob, brier=(prob - r.finish) ** 2)
            )
    scores = pd.DataFrame(scores)
    scores.to_csv(DOC / "skill.csv", index=False)
    print(scores.groupby("model")[["p", "actual", "brier"]].mean())


def manifest():
    files = [
        p for p in DOC.iterdir() if p.name not in ("README.md", "manifest.json") and p.is_file()
    ]
    files += list(Path(__file__).resolve().parent.glob("horizon*.py"))
    (DOC / "manifest.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}, indent=2)
        + "\n"
    )


def report():
    reps = verify()
    df = pd.DataFrame(r for panel in PANELS for r in scores(panel))
    df.to_csv(DOC / "paired.csv", index=False)
    means = df.drop(columns="seed").groupby(["panel", "name"]).mean()
    means.to_csv(DOC / "means.csv")
    intervals = paired(read("test"))
    intervals.to_csv(DOC / "intervals.csv", index=False)
    decisions = gates(means, intervals)
    decisions.to_csv(DOC / "gates.csv", index=False)
    print(
        means[["finishes", "reserve_finishes", "landouts", "timeouts", "course_speed_delta_kmh"]]
        .round(2)
        .to_string()
    )
    print(decisions.to_string(index=False))
    read("deterioration").groupby(["change", "name"]).agg(
        starts=("day", "size"), finishes=("finish", "sum"), reserve=("safe", "sum")
    ).to_csv(DOC / "breakdown.csv")
    planning(reps)
    prediction_skill()
    manifest()


if __name__ == "__main__":
    report()
