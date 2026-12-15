"""Analyze paired flights and a preflight choice of pilot family."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from relay_score import ARMS, DOC, REFS, tasks

NAMES = (*REFS, "forecast", *ARMS)


def analyze():
    d = pd.concat(
        [pd.read_csv(DOC / f"{k}.csv", dtype={"day": str}) for k in ("controls", "switches")],
        ignore_index=True,
    )
    assert len(d) == 1092 and not d.duplicated(["panel", "seed", "name", "train_seed"]).any()
    assert set(d[["panel", "day", "seed", "declared"]].itertuples(index=False, name=None)) == set(
        tasks()
    )
    groups = d.groupby(["panel", "seed"])
    assert groups.size().eq(14).all() and groups.fingerprint.nunique().eq(1).all()
    assert groups.sky.nunique().eq(1).all() and d.energy_error.between(0, 1e-6).all()
    assert d.finish.eq(d.outcome == "finished").all()
    assert d.safe.eq((d.finish == 1) & (d.min_alt >= 300)).all()
    picks = json.loads((DOC / "plan.json").read_text())["choices"]
    chosen = d[d.name == d.day.map(picks)].copy()
    chosen["name"] = "forecast"
    d = pd.concat([d, chosen], ignore_index=True)
    d["speed"] = 3600 * d.km / d.seconds
    d["floor"] = d.outcome == "landed_out"
    d["timeout"] = d.outcome == "timeout"
    d["weight"] = 1 / d.groupby(["panel", "seed", "name"]).finish.transform("size")
    assert np.allclose(d.groupby(["panel", "seed"]).weight.sum(), 7)
    ref = d[d.name == "cockpit"][["panel", "seed", "speed", "finish", "circle_s"]]
    d = d.merge(ref, on=["panel", "seed"], suffixes=("", "_ref"), validate="many_to_one")
    rows = []
    for (p, n), g in d.groupby(["panel", "name"]):
        common = g[(g.finish == 1) & (g.finish_ref == 1)]

        def avg(x):
            return np.average(x, weights=common.weight) if len(common) else np.nan

        rows.append(
            dict(
                panel=p,
                name=n,
                starts=g.seed.nunique(),
                **{
                    m: np.average(g[m], weights=g.weight)
                    for m in ["finish", "safe", "floor", "timeout"]
                },
                common=common.weight.sum(),
                speed_delta=avg(common.speed - common.speed_ref),
                circle_delta=avg((common.circle_s - common.circle_s_ref) / 60),
            )
        )
    table = pd.DataFrame(rows).set_index(["panel", "name"])
    assert np.allclose(table.finish + table.floor + table.timeout, 1)
    dates = d[d.panel == "normal"].groupby(["day", "name"]).finish.mean().unstack()
    assert dates.shape == (24, 7)
    ix = np.random.default_rng(467000000).integers(24, size=(10000, 24))
    stats = []
    for n in NAMES[4:]:
        for ref in REFS:
            delta = (dates[n] - dates[ref]).to_numpy()
            lo, hi = np.quantile(delta[ix].mean(axis=1), [0.025, 0.975])
            stats.append(dict(name=n, reference=ref, delta=delta.mean(), lower=lo, upper=hi))
    return table, pd.DataFrame(stats)


def plot(table):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), sharey=True)
    fig.subplots_adjust(left=0.16, bottom=0.19, top=0.73, wspace=0.15, right=0.98)
    fig.text(0.035, 0.90, "Does changing pilots help?", size=21, weight="bold", color="#123349")
    fig.text(
        0.035,
        0.83,
        "Dark green shows finishes with 300 m throughout. Light green adds finishes that dipped below reserve.",
        color="#41596b",
    )
    for ax, p, title in zip(
        axes,
        ["normal", "joint", "confirm"],
        ["Forecast tasks · 48", "Combined changes · 24", "Confirmation · 6"],
        strict=True,
    ):
        g = table.loc[p].loc[list(NAMES)]
        for col, c in [("finish", "#9adac6"), ("safe", "#00796a")]:
            ax.barh(range(7), 100 * g[col], height=0.6, color=c)
        for i, v in enumerate(g.finish):
            ax.text(v * 100 + 2, i, f"{100 * v:.1f}%", va="center", size=10)
        ax.set(
            yticks=range(7),
            yticklabels=[
                "Autonomous",
                "Cockpit SAC",
                "Strategic PPO",
                "Mixed PPO",
                "Preflight choice",
                "In-flight PPO",
                "Randomized PPO",
            ],
            xlim=(0, 108),
            ylim=(6.6, -0.6),
            xticks=[],
        )
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", weight="bold", size=12)
        ax.axhline(3.5, c="#afc2cd", lw=1)
        ax.spines[:].set_visible(False)
    fig.text(
        0.035,
        0.062,
        "Simulation only. Counts are scenarios per pilot. Three seeds per learned manager or switcher. Preflight averages the chosen family.",
        size=9,
    )
    fig.savefig(DOC / "comparison.png", dpi=125)


if __name__ == "__main__":
    scores, ci = analyze()
    scores.to_csv(DOC / "summary.csv")
    ci.to_csv(DOC / "intervals.csv", index=False)
    plot(scores)
    print(scores.round(3).to_string(), ci.round(3).to_string())
