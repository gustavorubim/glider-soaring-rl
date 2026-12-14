"""Paired per-date outcomes and development-independent completion forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest, study
from overnight.efficiency import shared_efficiency
from scipy.optimize import minimize
from scipy.special import expit
from season import REPORT, ROOT, table
from season_fixed import controls
from season_score import BASE, jobs_for
from season_train import RECIPES

PANELS = ("validation", "confirm", "test", "challenge", "stress", "regression")


def read(name):
    return pd.read_csv(REPORT / f"{name}.csv", dtype={"day": str})


def audit_rows():
    """Check cached jobs against the original declarations, seeds and checkpoint locks."""
    primary = json.loads((REPORT / "test.json").read_text())
    stages = [*PANELS, "probability", "options", "fixed"]
    if (REPORT / "early.json").exists():
        stages.append("early")
    for stage in stages:
        lock = json.loads((REPORT / f"{stage}.json").read_text())
        if (
            lock["inputs"] != primary["inputs"]
            or not lock["models"].items() <= primary["models"].items()
        ):
            raise ValueError(f"Different inputs or weights on {stage}")
        if stage == "early":
            continue
        df = read(stage)
        if stage == "fixed":
            expected = list(controls())
            actual = [("fixed", r.day, r.seed, r.decision, r.name, 0) for r in df.itertuples()]
        else:
            expected = jobs_for(stage)
            actual = [
                (r.panel, r.day, r.seed, r.change, r.name, r.train_seed) for r in df.itertuples()
            ]
        if sorted(actual) != sorted(expected) or len(actual) != lock["jobs"]:
            raise ValueError(f"Missing, duplicate or mismatched {stage} results")
        assert df.energy_error.between(0, 1e-6).all()
        assert df.outcome.isin(["finished", "timeout", "landed_out"]).all()
        assert (
            df.groupby("seed").fingerprint.nunique().eq(1).all()
            if stage == "fixed"
            else df.groupby(["seed", "change"]).fingerprint.nunique().eq(1).all()
        )


def screening():
    planned = read("test")
    fixed = read("fixed")
    rows = []
    for name in BASE:
        all_days = fixed[fixed.name == name]
        take = all_days[all_days.decision == "accepted"]
        skip = all_days[all_days.decision == "declined"]
        active = planned[planned.name == name]
        assert set(active.day) == set(take.day)
        assert dict(zip(active.day, active.seed, strict=True)) == dict(
            zip(take.day, take.seed, strict=True)
        )
        for label, g in [
            ("fixed_all", all_days),
            ("fixed_declined", skip),
            ("fixed_accepted", take),
            ("planned", active),
        ]:
            rows.append(
                dict(
                    name=name,
                    scenario=label,
                    **study.B.totals(g.to_dict("records")),
                    credited_km=(g.km * g.finish).sum(),
                    km_per_offer=(g.km * g.finish).sum() / len(all_days),
                )
            )
    pd.DataFrame(rows).to_csv(REPORT / "screening.csv", index=False)


def features(day):
    wx, p, _ = table()[day]
    u, v, z, c, q = wx[p.hour]
    return [
        1,
        (z - 1400) / 600,
        (q - 300) / 180,
        (np.hypot(u, v) - 5) / 3,
        (c - 50) / 50,
        (p.km - 60) / 40,
    ]


def probabilities():
    out = []
    train = read("probability")
    test = read("test")
    if set(train.day) & set(test.day):
        raise ValueError("Date overlap")
    for name, g in train.groupby("name"):
        x = np.array([features(day) for day in g.day])
        y = g.finish.to_numpy()

        def loss(b):
            logits = x @ b
            return (
                (np.logaddexp(0, logits) - logits * y).sum()
                + 2 * np.sum(b[1:] ** 2)
                + 0.25 * b[0] ** 2
            )

        fit = minimize(loss, np.zeros(x.shape[1]), tol=1e-5)
        if not fit.success:
            raise ValueError(fit.message)
        for r in test[test.name == name].itertuples():
            p = float(expit(np.dot(features(r.day), fit.x)))
            out.append(
                dict(
                    name=name,
                    day=r.day,
                    p=p,
                    actual=r.finish,
                    brier=(p - r.finish) ** 2,
                    constant=((1 + y.sum()) / (len(y) + 2) - r.finish) ** 2,
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(REPORT / "probabilities.csv", index=False)
    print(df.groupby("name")[["p", "actual", "brier", "constant"]].mean())


def scores(panel):
    df = read(panel)
    assert df.energy_error.max() < 1e-6
    assert (df.finish == (df.outcome == "finished")).all()
    assert (df.safe == ((df.finish == 1) & (df.min_alt >= 300))).all()
    ref = df[df.name == "autonomous"].sort_values("seed")
    n = len(read("offers").query("split=='test'")) if panel == "test" else None
    if n is not None:
        assert set(ref.day) == {d for d, (_, p, s) in table().items() if p and s == "test"}
    assert set(df.name) == {"autonomous", "cockpit", *RECIPES}
    for (name, s), g in df.groupby(["name", "train_seed"]):
        g = g.sort_values("seed")
        pairs = shared_efficiency(ref.to_dict("records"), g.to_dict("records"))
        assert list(g.sky) == list(ref.sky)
        delta = g.finish.to_numpy() - ref.finish.to_numpy()
        credit = g.km * g.finish
        yield dict(
            panel=panel,
            name=name,
            seed=s,
            **study.B.totals(g.to_dict("records")),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            km_per_offer=credit.sum() / n if n is not None else None,
            km_per_start=credit.mean(),
            circling_pct=100 * g.circle_s.sum() / g.seconds.sum(),
            flat_pct=100 * g.flat_s.sum() / g.turn_s.sum() if g.turn_s.sum() else None,
            turn_energy_mps=g.turn_gain.sum() / g.turn_s.sum() if g.turn_s.sum() else None,
            centering=g.actual.sum() / g.near.sum() if g.near.sum() else None,
            bank_deg_s=np.degrees(g.bank_travel.sum() / g.seconds.sum()),
            speed_change=g.speed_motion.sum() / g.seconds.sum(),
            **pairs,
        )


def differences():
    df = read("test")
    rows = []
    for metric in ["finish", "safe"]:
        pivot = df.pivot_table(index="day", columns="name", values=metric, aggfunc="mean")
        rng = np.random.default_rng(377000000)
        days = rng.integers(len(pivot), size=(10000, len(pivot)))
        for ref in ("autonomous", "cockpit"):
            for name in pivot:
                delta = (pivot[name] - pivot[ref]).to_numpy()
                lo, hi = np.quantile(delta[days].mean(axis=1), [0.025, 0.975])
                rows.append(
                    dict(
                        metric=metric,
                        name=name,
                        reference=ref,
                        delta=delta.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(REPORT / "paired-intervals.csv", index=False)


def report():
    assert len(read("offers")) == len(table())
    audit_rows()
    screening()
    df = pd.DataFrame(row for panel in PANELS for row in scores(panel))
    df.to_csv(REPORT / "paired.csv", index=False)
    means = df.drop(columns="seed").groupby(["panel", "name"]).mean()
    means.to_csv(REPORT / "means.csv")
    gates = []
    for name in RECIPES:
        rows = {}
        for panel in ("test", "confirm", "challenge", "regression"):
            x = means.loc[panel, ["finishes", "reserve_finishes"]]
            delta = x.loc[name] - x.loc[["autonomous", "cockpit"]].max()
            rows[panel] = bool((delta > 0).all() if panel == "test" else (delta >= 0).all())
        gates.append(dict(name=name, advance=all(rows.values()), **rows))
    pd.DataFrame(gates).to_csv(REPORT / "gates.csv", index=False)
    print(
        means.loc["test"][
            [
                "finishes",
                "reserve_finishes",
                "landouts",
                "timeouts",
                "km_per_offer",
                "course_speed_delta_kmh",
            ]
        ].round(2)
    )
    print(pd.DataFrame(gates))
    differences()
    probabilities()
    options = read("options")
    assert (options.finish + options.diverted == (options.outcome == "finished")).all()
    options.groupby(["name", "change", "destination", "outcome"]).size().rename("flights").to_csv(
        REPORT / "options-summary.csv"
    )
    print(options.groupby(["name", "change"])[["finish", "diverted", "safe"]].sum())
    for panel in ("test", "challenge", "stress", "regression"):
        scoreset = read(panel)
        keys = ["name", "change"] if panel in ("challenge", "stress") else ["name", "day"]
        scoreset.groupby(keys).agg(
            starts=("finish", "size"), finished=("finish", "sum"), reserve=("safe", "sum")
        ).to_csv(REPORT / f"{panel}-breakdown.csv")


def manifest():
    files = [
        p for p in REPORT.iterdir() if p.is_file() and p.name not in ("manifest.json", "README.md")
    ]
    files += list(Path(__file__).parent.glob("season*.py"))
    (REPORT / "manifest.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    report()
    manifest()
