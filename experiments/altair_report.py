"""Audited date-paired estimates for the direct policy experiment."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from altair_score import (
    ARMS,
    DOC,
    KEYS,
    REFS,
    ROOT,
    SEEDS,
    STAGES,
    TESTS,
    jobs,
    read,
    references,
)
from cockpit_train import digest
from stride_report import summary

RATES = ["completion", "reserve"]
NAMES = (*REFS, *ARMS)
MAIN = ("primary", "legacy", "confirm", "fading")


def flights():
    df = pd.concat([references(), *(read(k) for k in STAGES)], ignore_index=True)
    return df[df.panel != "recheck"].copy()


def audit():
    meta = json.loads((DOC / "training.json").read_text())
    fixed = meta["inputs"].copy()
    checks = {(r["name"], r["train_seed"]): r["sha256"] for r in meta["runs"]}
    assert set(checks) == {(n, s) for n in ARMS for s in SEEDS}
    for stage in STAGES:
        lock = json.loads((DOC / f"{stage}.json").read_text())
        for k, v in lock["inputs"].items():
            assert fixed.setdefault(k, v) == v
        df = read(stage)
        expected = list(jobs(stage))
        assert lock["jobs"] == len(df) == len(set(expected))
        assert sorted(expected) == sorted(df[KEYS].itertuples(index=False, name=None))
        if stage != "controls":
            assert lock["models"] == {f"{n}-{s}": v for (n, s), v in checks.items()}
    df = flights()
    assert not df.duplicated(KEYS).any()
    assert set(df.panel) == set(MAIN + TESTS)
    assert df.groupby(["panel", "seed"]).size().eq(29).all()
    assert df.groupby(["panel", "seed"]).fingerprint.nunique().eq(1).all()
    assert df.groupby(["panel", "seed"]).sky.nunique().eq(1).all()
    assert df.groupby("seed").day.nunique().eq(1).all()
    assert df.energy_error.between(0, 1e-6).all()
    assert df.outcome.isin(["finished", "landed_out", "timeout"]).all()
    assert df.finish.eq(df.outcome == "finished").all()
    assert df.safe.eq((df.finish == 1) & (df.min_alt >= 300)).all()
    audit_seeds = set(df[df.panel == "joint"].seed)
    assert len(audit_seeds) == 11
    assert all(set(df[df.panel == p].seed) == audit_seeds for p in TESTS)
    part = df[
        df.seed.isin(audit_seeds) & df.panel.isin(["primary", "noise", "delay", "clouds", "drag"])
    ]
    assert part.groupby("seed").sky.nunique().eq(1).all()
    keys = ["day", "seed", "name", "train_seed"]
    repeat = read("controls").query("panel=='recheck'").set_index(keys)
    saved = references().query("panel=='primary'").set_index(keys).loc[repeat.index]
    assert len(repeat) == 8
    for k in ["fingerprint", "outcome", "safe", "seconds"]:
        assert repeat[k].eq(saved[k]).all(), k
    np.testing.assert_allclose(repeat.min_alt, saved.min_alt, atol=1e-6)
    print(len(df), "scored rows plus", len(repeat), "exact reference rechecks")


def differences(primary):
    rows = []
    for metric in ("finish", "safe"):
        p = primary.pivot_table(index="day", columns="name", values=metric, aggfunc="mean")
        assert len(p) == 41 and not p.isna().any().any()
        draws = np.random.default_rng(458000000).integers(len(p), size=(10000, len(p)))

        def record(n, ref, d):
            lo, hi = np.quantile(d.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(name=n, reference=ref, metric=metric, delta=d.mean(), lower=lo, upper=hi)
            )

        for n in ARMS:
            for ref in (*REFS, "basic", "medium"):
                if ref != n:
                    record(n, ref, p[n] - p[ref])
        record("integrated", "instruments", p.integrated - p.instruments)
        record("integrated", "polar", p.integrated - p.polar)
        record("netto", "factorial", (p.polar - p.basic + p.integrated - p.instruments) / 2)
        record(
            "cockpit_inputs", "factorial", (p.instruments - p.basic + p.integrated - p.polar) / 2
        )
    return pd.DataFrame(rows)


def gates(means, ci):
    decisions = []
    for n in ARMS:
        x = means.loc["primary", RATES]
        checks = dict(primary=bool((x.loc[n] > x.loc[list(REFS)].max()).all()))
        for key in ("confirm", "fading", "legacy", "joint"):
            other = means.loc[key, RATES]
            checks[key] = bool((other.loc[n] >= other.loc["autonomous"]).all())
        for r in ("autonomous", "mixed"):
            checks[f"bound_{r}"] = bool(
                ci[(ci.name == n) & (ci.reference == r) & (ci.metric == "finish")].lower.item() > 0
            )
        decisions.append(dict(name=n, promote=all(checks.values()), **checks))
    return pd.DataFrame(decisions)


def audit_effects(df):
    rows = []
    for n, g in df.groupby("name"):
        for metric in ("finish", "safe"):
            p = (
                g[g.panel.isin(["primary", *TESTS])]
                .pivot(index=["seed", "train_seed"], columns="panel", values=metric)
                .dropna()
            )
            assert len(p) == (11 if n in ("autonomous", "cockpit") else 33)
            for key in TESTS:
                delta = p[key] - p.primary
                rows.append(
                    dict(
                        name=n,
                        metric=metric,
                        stress=key,
                        starts=len(p),
                        control=p.primary.sum(),
                        observed=p[key].sum(),
                        gained=(delta > 0).sum(),
                        lost=(delta < 0).sum(),
                        delta=delta.mean(),
                    )
                )
    return pd.DataFrame(rows)


def manifest():
    paths = [
        p for p in DOC.iterdir() if p.is_file() and p.name not in ("README.md", "manifest.json")
    ]
    paths += list(Path(__file__).resolve().parent.glob("altair*.py"))
    (DOC / "manifest.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}, indent=2)
        + "\n"
    )


def report():
    audit()
    df = flights()
    totals = summary(df)
    totals.to_csv(DOC / "paired.csv", index=False)
    means = totals.drop(columns="train_seed").groupby(["panel", "name"]).mean()
    means.to_csv(DOC / "means.csv")
    ci = differences(df[df.panel == "primary"])
    ci.to_csv(DOC / "intervals.csv", index=False)
    checks = gates(means, ci)
    checks.to_csv(DOC / "gates.csv", index=False)
    audit_effects(df).to_csv(DOC / "effects.csv", index=False)
    print(means.loc["primary", ["completion", "reserve", "course_speed_delta_kmh"]].round(3))
    print(checks)
    manifest()


if __name__ == "__main__":
    report()
