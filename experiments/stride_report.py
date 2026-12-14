"""Reconcile physical scores, keep planning separate and apply the frozen decision rules."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest, study
from overnight.efficiency import shared_efficiency
from stride_score import (
    ARMS,
    BASE,
    DOC,
    KEYS,
    NAMES,
    REFS,
    ROOT,
    STAGES,
    calendar,
    jobs,
    read,
    seeds,
)

PANELS = ("primary", "confirm", "fading", "legacy")
RATES = ["completion", "reserve"]


def flights():
    return pd.concat([read("reference"), read("candidates")], ignore_index=True)


def audit():
    training = json.loads((DOC / "training.json").read_text())
    weights = {f"{r['name']}-{r['train_seed']}": r["sha256"] for r in training["runs"]}
    assert len(weights) == 12
    for n in BASE:
        weights[f"{n}-0"] = json.loads((ROOT / f"models/{n}_pilot/run.json").read_text())["sha256"]
    frozen = training["inputs"].copy()
    data = []
    for stage in STAGES:
        df = read(stage)
        lock = json.loads((DOC / f"{stage}.json").read_text())
        expected = list(jobs(stage))
        assert len(df) == len(set(expected)) == lock["jobs"]
        assert sorted(expected) == sorted(df[KEYS].itertuples(index=False, name=None))
        assert lock["models"] == {
            f"{n}-{s}": weights[f"{n}-{s}"] for n, s in {k[-2:] for k in expected}
        }
        for key, value in lock["inputs"].items():
            assert frozen.setdefault(key, value) == value
        data.append(df)
    df = pd.concat(data, ignore_index=True)
    assert not df.duplicated(KEYS[1:]).any()
    assert df.groupby(["seed", "change"]).sky.nunique().eq(1).all()
    assert df.groupby(["seed", "change", "declared"]).fingerprint.nunique().eq(1).all()
    assert df.energy_error.between(0, 1e-6).all()
    assert df.outcome.isin(["finished", "landed_out", "timeout"]).all()
    assert df.finish.eq(df.outcome == "finished").all()
    assert df.safe.eq((df.finish == 1) & (df.min_alt >= 300)).all()
    assert (df[df.declared > 0].eval("abs(km-declared)") < 1e-6).all()
    print(len(df), "audited flights")
    return len(df)


def summary(df):
    rows = []
    for panel, g in df.groupby("panel"):
        ref = g[g.name == "autonomous"].to_dict("records")
        for (n, s), a in g.groupby(["name", "train_seed"]):
            flights = a.to_dict("records")
            rows.append(
                dict(
                    panel=panel,
                    name=n,
                    train_seed=s,
                    **study.B.totals(flights),
                    completion=a.finish.mean(),
                    reserve=a.safe.mean(),
                    **shared_efficiency(ref, flights),
                    circle_pct=100 * a.circle_s.sum() / a.seconds.sum(),
                    bank_rate=np.degrees(a.bank_travel.sum() / a.seconds.sum()),
                    unproductive_turn_pct=100 * a.flat_s.sum() / max(1, a.turn_s.sum()),
                    turn_energy_rate=a.turn_gain.sum() / max(1, a.turn_s.sum()),
                )
            )
    return pd.DataFrame(rows)


def versus_strategic(df):
    """Match both the simulator draw and the PPO initialization."""
    rows = []
    for (panel, s), g in df[df.train_seed != 0].groupby(["panel", "train_seed"]):
        control = g[g.name == "strategic"]
        index = control.set_index("seed").finish
        for n in ARMS:
            sub = g[g.name == n]
            diff = sub.set_index("seed").finish - index
            assert not diff.isna().any()
            rows.append(
                dict(
                    panel=panel,
                    train_seed=s,
                    name=n,
                    gained=int((diff == 1).sum()),
                    lost=int((diff == -1).sum()),
                    **shared_efficiency(control.to_dict("records"), sub.to_dict("records")),
                )
            )
    return pd.DataFrame(rows)


def intervals(df):
    rows = []
    for metric in ("finish", "safe"):
        g = df.pivot_table(index="day", columns="name", values=metric, aggfunc="mean")
        assert len(g) == 41 and not g.isna().any().any()
        sample = np.random.default_rng(439000000).integers(len(g), size=(10000, len(g)))

        def add(n, ref, d):
            values = d.to_numpy()
            lo, hi = np.quantile(values[sample].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(name=n, reference=ref, metric=metric, delta=d.mean(), lower=lo, upper=hi)
            )

        for n in ("strategic", *ARMS):
            for ref in REFS:
                if n != ref:
                    add(n, ref, g[n] - g[ref])
        add("combined", "mixed", g.combined - g.mixed)
        add("combined", "predictive", g.combined - g.predictive)
        add("mix_effect", "factorial", (g.mixed - g.strategic + g.combined - g.predictive) / 2)
        add("cue_effect", "factorial", (g.predictive - g.strategic + g.combined - g.mixed) / 2)
        add("interaction", "factorial", g.combined - g.mixed - g.predictive + g.strategic)
    return pd.DataFrame(rows)


def gates(means, ci):
    checks = []
    for n in ARMS:
        tests = {}
        for panel in PANELS:
            x = means.loc[panel, RATES]
            delta = x.loc[n] - x.loc[list(REFS)].max()
            tests[panel] = bool((delta > 0).all() if panel == "primary" else (delta >= 0).all())
        for ref in ["autonomous", "strategic"]:
            tests[f"bound_{ref}"] = (
                ci.loc[
                    (ci.name == n) & (ci.reference == ref) & (ci.metric == "finish"), "lower"
                ].item()
                > 0
            )
        checks.append(dict(name=n, promote=all(tests.values()), **tests))
    return pd.DataFrame(checks)


def planner(primary):
    df = pd.concat([primary, read("routes")], ignore_index=True)
    decisions = read("declarations")
    offers = calendar("test")
    v2 = {r["day"]: r["v2"] for r in offers if r["launch"]}
    rows = []
    dates = []
    skill = []
    for n in NAMES:
        pick = decisions[decisions.name == n].set_index("day")
        assert len(pick) == len(v2) and set(pick.index) == set(v2)
        runs = df[df.name == n]
        for plan, choices in (
            ("fixed", dict.fromkeys(v2, 60)),
            ("v2", v2),
            ("risk", pick.km.to_dict()),
        ):
            sub = runs[runs.declared == runs.day.map(choices)].copy()
            assert len(sub) == 2 * len(v2) * len(seeds(n))
            assert (sub.groupby(["seed", "train_seed"]).size() == 1).all()
            sub["credit"] = sub.finish * sub.declared
            earned = sub.groupby("day").credit.mean()
            rates = sub.groupby("day")[["finish", "safe"]].mean()
            for row in offers:
                d = row["day"]
                dates.append(
                    dict(name=n, planner=plan, day=d, km=choices.get(d, 0), credit=earned.get(d, 0))
                )
            rows.append(
                dict(
                    name=n,
                    planner=plan,
                    **study.B.totals(sub.to_dict("records")),
                    completion=sub.finish.mean(),
                    reserve=sub.safe.mean(),
                    km_per_offer=earned.sum() / len(offers),
                    mean_declaration=sub.declared.mean(),
                )
            )
            if plan == "risk":
                for d, r in rates.iterrows():
                    skill.append(
                        dict(
                            name=n,
                            day=d,
                            qualifies=pick.loc[d, "qualifies"],
                            predicted=pick.loc[d, "p_finish"],
                            predicted_reserve=pick.loc[d, "p_reserve"],
                            observed=r.finish,
                            observed_reserve=r.safe,
                        )
                    )
    credit = pd.DataFrame(dates)
    credit.to_csv(DOC / "credit.csv", index=False)
    differences = []
    sample = np.random.default_rng(439000000).integers(len(offers), size=(10000, len(offers)))
    for name, g in credit.groupby("name"):
        a = g.pivot(index="day", columns="planner", values="credit")
        assert len(a) == 60 and not a.isna().any().any()
        for ref in ("fixed", "v2"):
            change = (a.risk - a[ref]).to_numpy()
            lo, hi = np.quantile(change[sample].mean(axis=1), [0.025, 0.975])
            differences.append(
                dict(
                    name=name,
                    reference=ref,
                    delta=change.mean(),
                    lower=lo,
                    upper=hi,
                    won=(change > 0).sum(),
                    lost=(change < 0).sum(),
                )
            )
    pd.DataFrame(differences).to_csv(DOC / "distance-intervals.csv", index=False)
    pd.DataFrame(skill).to_csv(DOC / "calibration.csv", index=False)
    table = pd.DataFrame(rows)
    checks = []
    for n, g in table.groupby("name"):
        x = g.set_index("planner")
        ref = x.loc[["fixed", "v2"]]
        v = x.loc["risk"]
        tests = dict(
            distance=v.km_per_offer > ref.km_per_offer.max(),
            reserve=v.reserve_finishes >= ref.reserve_finishes.max(),
            floor=v.landouts <= ref.landouts.min(),
        )
        checks.append(dict(name=n, reference=n in REFS, passes=all(tests.values()), **tests))
    pd.DataFrame(checks).to_csv(DOC / "planner-gates.csv", index=False)
    table.to_csv(DOC / "planners.csv", index=False)
    return table


def sensitivity():
    ref = read("reference").query("panel=='primary' and name=='autonomous'")
    df = pd.concat([ref, read("probe"), read("vario")], ignore_index=True)
    assert len(df) == 7 * 82 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert not df.duplicated(["name", "seed"]).any()
    assert df.safe.eq((df.finish == 1) & (df.min_alt >= 300)).all()
    assert df.finish.eq(df.outcome == "finished").all()
    sample = np.random.default_rng(439000000).integers(41, size=(10000, 41))
    rows = []
    for name, g in df.groupby("name"):
        assert len(g) == 82
        delta = g.groupby("day").finish.mean() - ref.groupby("day").finish.mean()
        assert len(delta) == 41 and not delta.isna().any()
        lo, hi = np.quantile(delta.to_numpy()[sample].mean(axis=1), [0.025, 0.975])
        rows.append(
            dict(
                name=name,
                **study.B.totals(g.to_dict("records")),
                circle_pct=100 * g.circle_s.sum() / g.seconds.sum(),
                delta=delta.mean(),
                lower=lo,
                upper=hi,
            )
        )
    return pd.DataFrame(rows)


def manifest():
    files = [
        p for p in DOC.iterdir() if p.is_file() and p.name not in ("README.md", "manifest.json")
    ]
    files += list(Path(__file__).resolve().parent.glob("stride*.py"))
    (DOC / "manifest.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}, indent=2)
        + "\n"
    )


def report():
    audit()
    sensitivity().to_csv(DOC / "sensitivity.csv", index=False)
    all_flights = flights()
    primary = all_flights[all_flights.panel == "primary"]
    totals = summary(all_flights)
    versus_strategic(all_flights).to_csv(DOC / "versus-strategic.csv", index=False)
    totals.to_csv(DOC / "paired.csv", index=False)
    means = totals.drop(columns="train_seed").groupby(["panel", "name"]).mean()
    means.to_csv(DOC / "means.csv")
    ci = intervals(primary)
    ci.to_csv(DOC / "intervals.csv", index=False)
    decisions = gates(means, ci)
    decisions.to_csv(DOC / "gates.csv", index=False)
    print(means[["completion", "reserve", "course_speed_delta_kmh"]].round(3))
    print(decisions)
    print(planner(primary)[["name", "planner", "completion", "reserve", "km_per_offer"]].round(3))
    manifest()


if __name__ == "__main__":
    report()
