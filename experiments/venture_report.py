"""Reconstruct the comparison from audited CSVs. Bootstrap dates, never individual seeds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest, study
from overnight.efficiency import shared_efficiency
from venture_plan import DOC, ROOT
from venture_score import BASE, BUDGET, STAGES, STEPS, choose, jobs

REFERENCES = ("autonomous", "cockpit", "one")
KEYS = ["panel", "day", "seed", "change", "declared", "name", "train_seed", "budget"]


def read(name):
    return pd.read_csv(DOC / f"{name}.csv", dtype={"day": str})


def selection():
    return json.loads((DOC / "selection.json").read_text())


def audit():
    chosen = selection()
    assert chosen == choose(read("validation"))
    runs = json.loads((DOC / "training.json").read_text())["runs"]
    trained = {(r["name"], r["train_seed"], r["budget"]): r["sha256"] for r in runs}
    assert len(trained) == 24
    fixed = {}
    tables = []
    for stage in STAGES:
        data = read(stage)
        lock = json.loads((DOC / f"{stage}.json").read_text())
        for key, h in lock["inputs"].items():
            assert fixed.setdefault(key, h) == h
        expected = list(jobs(stage, chosen))
        assert len(set(expected)) == len(data) == lock["jobs"]
        assert sorted(expected) == sorted(data[KEYS].itertuples(index=False, name=None))
        for n, s, b in {j[-3:] for j in expected}:
            if s:
                value = trained["strategic" if n == "strategic" else "recurrent", s, b]
            else:
                tag = "autonomous" if n == "oracle" else n
                value = json.loads((ROOT / f"models/{tag}_pilot/run.json").read_text())["sha256"]
            assert value == lock["models"][f"{n}-{s}-{b}"]
        tables.append(data)
    df = pd.concat(tables)
    assert df.groupby(["seed", "change"]).sky.nunique().eq(1).all()
    assert df.groupby(["seed", "declared", "change"]).fingerprint.nunique().eq(1).all()
    assert df.energy_error.between(0, 1e-6).all()
    assert df.outcome.isin(["finished", "landed_out", "timeout"]).all()
    assert (df.finish == (df.outcome == "finished")).all()
    assert (df.safe == ((df.finish == 1) & (df.min_alt >= 300))).all()
    print(len(df), "paired flight rows verified")


def flights(panel):
    parts = {"primary": ["baselines", "primary"], "fading": ["fading_refs", "fading"]}.get(
        panel, [panel]
    )
    df = pd.concat([read(k) for k in parts], ignore_index=True)
    budget = selection()["budget"]["recurrent"]
    if budget == BUDGET:
        df = pd.concat([df, df[df.name == "one"].assign(name="recurrent")])
    if panel == "primary" and budget == STEPS[-1]:
        df = pd.concat([df, df[df.name == "recurrent"].assign(name="terminal")])
    return df


def summarize(panel, df, km):
    ref = df[df.name == "autonomous"].to_dict("records")
    for (name, s), g in df.groupby(["name", "train_seed"]):
        rows = g.to_dict("records")
        yield dict(
            panel=panel,
            declared=km,
            name=name,
            seed=s,
            **study.B.totals(rows),
            **shared_efficiency(ref, rows),
            circling_pct=100 * g.circle_s.sum() / g.seconds.sum(),
            bank_rate=np.degrees(g.bank_travel.sum() / g.seconds.sum()),
        )


def paired(df):
    rows = []
    for metric in ("finish", "safe"):
        p = df.pivot_table(index="day", columns="name", values=metric, aggfunc="mean")
        assert not p.isna().any().any()
        ids = np.random.default_rng(426000000).integers(len(p), size=(10000, len(p)))
        for ref in [*REFERENCES, "terminal"]:
            for n in p.columns:
                delta = (p[n] - p[ref]).to_numpy()
                lo, hi = np.quantile(delta[ids].mean(axis=1), [0.025, 0.975])
                rows.append(
                    dict(
                        name=n, reference=ref, metric=metric, delta=delta.mean(), lower=lo, upper=hi
                    )
                )
    return pd.DataFrame(rows)


def decisions(means, intervals):
    rows = []
    for n in ("recurrent", "strategic"):
        checks = {}
        for panel in ("primary", "confirm", "fading", "legacy"):
            x = means.loc[panel, ["finishes", "reserve_finishes"]]
            diff = x.loc[n] - x.loc[list(REFERENCES)].max()
            checks[panel] = bool((diff > 0).all() if panel == "primary" else (diff >= 0).all())
        bound = intervals[
            (intervals.name == n)
            & (intervals.reference == "autonomous")
            & (intervals.metric == "finish")
        ]
        checks["positive_interval"] = bool(bound.lower.item() > 0)
        rows.append(dict(name=n, promote=all(checks.values()), **checks))
    return pd.DataFrame(rows)


def feasibility():
    rows = []
    for panel, km in [("primary", 60), ("fading", 60), ("fading", 40)]:
        df = flights(panel)
        df = df[df.declared == km]
        p = df.pivot_table(index=["day", "seed"], columns="name", values="finish", aggfunc="max")
        assert not p.isna().any().any()
        baseline = p[["autonomous", "cockpit"]].max(axis=1)
        rows.append(
            dict(
                panel=panel,
                km=km,
                scenarios=len(p),
                oracle=p.oracle.sum(),
                either_package=baseline.sum(),
                any_unprivileged=p.drop(columns="oracle").max(axis=1).sum(),
                recovered_autonomous_misses=(
                    (p.autonomous == 0) & (p.drop(columns="oracle").max(axis=1) == 1)
                ).sum(),
                oracle_only_vs_packages=((p.oracle == 1) & (baseline == 0)).sum(),
                packages_only_vs_oracle=((p.oracle == 0) & (baseline == 1)).sum(),
                witnessed=p.max(axis=1).sum(),
                unresolved=(p.max(axis=1) == 0).sum(),
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(DOC / "feasibility.csv", index=False)
    print(data.to_string(index=False))


def plan_compare():
    df = pd.concat([read("baselines"), read("alternatives")])
    offers = read("offers").query("split=='test'").set_index("day")
    rows = []
    for name in BASE:
        pool = df[df.name == name]
        for choice in ("fixed", "v1", "v2"):
            match = (
                pool.declared == 60
                if choice == "fixed"
                else pool.declared == pool.day.map(offers[choice])
            )
            g = pool[match]
            assert len(g) == g.seed.nunique() == 2 * offers.launch.sum()
            rows.append(
                dict(
                    name=name,
                    planner=choice,
                    km_per_offer=(g.finish * g.declared).sum() / (2 * len(offers)),
                    **study.B.totals(g.to_dict("records")),
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(DOC / "planners.csv", index=False)
    checks = []
    for n in BASE:
        x = d[d.name == n].set_index("planner")
        ref = x.loc[["fixed", "v1"]]
        v = x.loc["v2"]
        checks.append(
            dict(
                name=n,
                distance=v.km_per_offer > ref.km_per_offer.max(),
                reserve=v.reserve_finishes >= ref.reserve_finishes.max(),
                floor=v.landouts <= ref.landouts.min(),
            )
        )
    pd.DataFrame(checks).to_csv(DOC / "planner-gates.csv", index=False)
    print(d.round(2).to_string(index=False))


def weather_comparison():
    """Each date gets equal weight, independently of the number of cloud samples."""
    raw = read("weather")
    errors = raw.pivot(index="day", columns="mode", values="mae")
    assert len(errors) == 60 and not errors.isna().any().any()
    sample = np.random.default_rng(426000000).integers(60, size=(10000, 60))
    rows = []
    for mode, df in raw.groupby("mode"):
        change = (errors[mode] - errors["v1"]).to_numpy()
        lo, hi = np.quantile(change[sample].mean(axis=1), [0.025, 0.975])
        rows.append(
            dict(
                mode=mode,
                mae=df.mae.mean(),
                rmse=np.sqrt(df.mse.mean()),
                coverage=df.coverage.mean(),
                better_dates=int((change < 0).sum()),
                difference=change.mean(),
                lower=lo,
                upper=hi,
            )
        )
    pd.DataFrame(rows).to_csv(DOC / "forecast-skill.csv", index=False)


def shortening():
    """Keep both draws paired when changing the task distance."""
    f = flights("fading")
    p = f.pivot(index=["name", "day", "seed"], columns="declared", values="finish")
    assert not p.isna().any().any()
    outcomes = pd.DataFrame(
        dict(
            both=p[40] * p[60],
            short_only=p[40] * (1 - p[60]),
            long_only=p[60] * (1 - p[40]),
            neither=(1 - p[40]) * (1 - p[60]),
        )
    )
    outcomes.groupby("name").sum().to_csv(DOC / "shortening.csv")


def report():
    audit()
    rows = []
    for panel in ("primary", "confirm", "legacy", "fading"):
        data = flights(panel)
        for km in [60, 40] if panel == "fading" else [0] if panel == "legacy" else [60]:
            rows.extend(
                summarize(panel if km != 40 else "shortened", data[data.declared == km], km)
            )
    df = pd.DataFrame(rows)
    df.to_csv(DOC / "paired.csv", index=False)
    means = df.drop(columns="seed").groupby(["panel", "name"]).mean()
    means.to_csv(DOC / "means.csv")
    intervals = paired(flights("primary"))
    intervals.to_csv(DOC / "intervals.csv", index=False)
    gates = decisions(means, intervals)
    gates.to_csv(DOC / "gates.csv", index=False)
    print(
        means[["finishes", "reserve_finishes", "landouts", "timeouts", "course_speed_delta_kmh"]]
        .round(2)
        .to_string()
    )
    print(gates)
    validation = read("validation")
    validation.groupby(["name", "budget", "train_seed"]).agg(
        starts=("seed", "size"),
        finishes=("finish", "sum"),
        reserve=("safe", "sum"),
        cost=("score_time", "mean"),
    ).to_csv(DOC / "learning.csv")
    feasibility()
    plan_compare()
    weather_comparison()
    shortening()


def manifest():
    files = [
        p for p in DOC.iterdir() if p.is_file() and p.name not in ("manifest.json", "README.md")
    ]
    files += list(Path(__file__).resolve().parent.glob("venture*.py"))
    (DOC / "manifest.json").write_text(
        json.dumps({f.relative_to(ROOT).as_posix(): digest(f) for f in sorted(files)}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    report()
    manifest()
