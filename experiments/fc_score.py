"""Paired flight estimates and out-of-sample decisions. Every course gets one vote."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1] / "docs/flight-computer"
OUTCOMES = ["finish", "safe", "score_time"]


def interval(a):
    a = np.asarray(a, dtype=float)
    if not len(a):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(12019)
    samples = rng.choice(a, (20000, len(a)), replace=True).mean(axis=1)
    return a.mean(), *np.quantile(samples, [0.025, 0.975])


def paired(a, b):
    a = a.set_index("seed").sort_index()
    b = b.set_index("seed").loc[a.index]
    assert a.index.is_unique and (a.family == b.family).all()
    mask = (a.finish * b.finish).astype(bool)
    result = dict(
        n=len(a),
        finishes=int(a.finish.sum()),
        reserve=int(a.safe.sum()),
        landouts=int((a.outcome == "landed_out").sum()),
        timeouts=int((a.outcome == "timeout").sum()),
        lost=int((a.finish < b.finish).sum()),
        rescued=int((a.finish > b.finish).sum()),
        shared=int(mask.sum()),
        deadline=a.score_time.mean(),
        minimum=a.minimum.mean() if "minimum" in a else a.min_alt.mean(),
    )
    metrics = dict(
        finish_pp=100 * (a.finish - b.finish),
        reserve_pp=100 * (a.safe - b.safe),
        deadline_pp=100 * (a.score_time - b.score_time),
        time_pct=100 * ((a.seconds / b.seconds)[mask] - 1),
        seconds=(a.seconds - b.seconds)[mask],
    )
    if "yaw35_s" in a:
        metrics.update(
            circle_min=(a.yaw35_s - b.yaw35_s)[mask] / 60,
            fast=a.fast_rate - b.fast_rate,
            changes=a.changes - b.changes,
        )
        result.update(
            speed=(a.km[mask] * 3600 / a.seconds[mask]).mean(),
            speed_delta=((a.km * 3600 / a.seconds) - (b.km * 3600 / b.seconds))[mask].mean(),
        )
    for key, series in metrics.items():
        result[key], result[key + "_lo"], result[key + "_hi"] = interval(series)
    return result


def save(df, name):
    df.to_csv(REPORT / (name + ".csv"), index=False, float_format="%.7g")


def scores(stage):
    df = pd.read_csv(REPORT / (stage + ".csv"))
    if stage == "screen" and (REPORT / "extra.csv").exists():
        df = pd.concat([df, pd.read_csv(REPORT / "extra.csv")])
    records = []
    refs = ["clean"]
    if stage == "confirm":
        followup = pd.read_csv(REPORT / "followup.csv")
        df = pd.concat([df, followup], ignore_index=True)
        assert not df.duplicated(["seed", "variant"]).any()
        assert df.groupby("seed").fingerprint.nunique().max() == 1
        assert df.groupby("variant").size().eq(120).all()
        refs += json.loads((REPORT / "selection.json").read_text())[:1]
    for ref in refs:
        for label, p in [("all", df), *df.groupby("panel")]:
            base = p[p.variant == ref]
            for name, a in p.groupby("variant"):
                records.append(dict(panel=label, variant=name, reference=ref, **paired(a, base)))
    comparison = pd.DataFrame(records)
    save(comparison, stage + "-paired")
    table = (
        df.groupby(["panel", "family", "variant"])[
            ["finish", "safe", "landout", "timeout", "score_time"]
        ]
        .agg(dict(finish="sum", safe="sum", landout="sum", timeout="sum", score_time="mean"))
        .reset_index()
    )
    save(table, stage + "-families")
    print(
        comparison[(comparison.panel == "all") & (comparison.reference == "clean")][
            [
                "variant",
                "finishes",
                "reserve",
                "lost",
                "rescued",
                "shared",
                "time_pct",
                "circle_min",
                "deadline",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


def fit_predict(x, y, test):
    # Independent, regularized local outcome estimates with a shared kernel.
    scale = np.maximum(x.std(0), 1e-6)
    d = ((test[:, None, :] - x[None, :, :]) / scale).clip(-4, 4)
    weights = np.exp(-0.125 * (d**2).sum(2)) + 0.015
    weights /= weights.sum(1, keepdims=True)
    return weights @ y, weights


def advice():
    from fc_choice import ACTIONS, FEATURES, RESPONSES

    df = pd.read_csv(REPORT / "decisions.csv")
    train = df[df.split != "extension"]
    test = df[df.split == "extension"]
    assert set(train.seed).isdisjoint(test.seed)
    predictions = []
    for key in ACTIONS:
        a = train[train.action == key].sort_values("seed")
        b = test[test.action == key].sort_values("seed").copy()
        pred, w = fit_predict(
            a[FEATURES].to_numpy(), a[OUTCOMES].to_numpy(), b[FEATURES].to_numpy()
        )
        for i, col in enumerate(OUTCOMES):
            b["p_" + col] = pred[:, i]
            b["base_" + col] = a[col].mean()
        b["effective_n"] = 1 / (w * w).sum(axis=1)
        duration = a.seconds.to_numpy() - a.tick.to_numpy()
        order = np.argsort(duration)
        cdf = np.cumsum(w[:, order], axis=1)
        for cut in (0.05, 0.5, 0.95):
            b[f"q{int(cut * 100)}"] = duration[order[np.argmax(cdf >= cut, axis=1)]]
        predictions.append(b)
    forecast = pd.concat(predictions)
    save(forecast, "forecasts")
    calibration = []
    for field in OUTCOMES[:2]:
        p = forecast["p_" + field]
        for name, h in [
            ("all", forecast),
            *forecast.groupby(pd.cut(p, np.linspace(0, 1, 6), include_lowest=True), observed=True),
        ]:
            calibration.append(
                dict(
                    field=field,
                    bin=str(name),
                    n=len(h),
                    predicted=h["p_" + field].mean(),
                    actual=h[field].mean(),
                    brier=((h["p_" + field] - h[field]) ** 2).mean(),
                    prior_brier=((h["base_" + field] - h[field]) ** 2).mean(),
                )
            )
    save(pd.DataFrame(calibration), "calibration")

    def choose(h):
        normal = h.loc["normal"]
        eligible = h[
            (h.p_finish >= normal.p_finish - 0.02)
            & (h.p_safe >= normal.p_safe - 0.02)
            & (h.p_score_time <= normal.p_score_time - 0.01)
        ]
        return "normal" if eligible.empty else eligible.p_score_time.idxmin()

    selected = {seed: choose(h.set_index("action")) for seed, h in forecast.groupby("seed")}
    advised = test[test.action == test.seed.map(selected)].copy()
    save(advised, "advised")
    baseline = test[test.action == "normal"]
    records = []
    for name, a in [*test.groupby("action"), ("advised", advised)]:
        records.append(dict(strategy=name, **paired(a, baseline)))
    for key in RESPONSES:
        delayed = test[
            test.action
            == test.seed.map({s: key if a == "leave" else a for s, a in selected.items()})
        ]
        records.append(dict(strategy="cue_" + key, **paired(delayed, baseline)))
    table = pd.DataFrame(records)
    save(table, "responses")
    print(
        table[
            ["strategy", "finishes", "reserve", "lost", "rescued", "shared", "seconds", "deadline"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(advised.action.value_counts(), len(train) // 4)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        if stage == "advice":
            advice()
        else:
            scores(stage)
