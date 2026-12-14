"""Separate the effect of declining dates from that of changing distance."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from altair_preflight import jobs, schedule
from altair_report import DOC, KEYS, NAMES, manifest, read, references, summary
from altair_visual import INK, LABELS, MUTED, TEAL, save


def panels():
    choices = read("schedule")
    pd.testing.assert_frame_equal(choices, schedule())
    planned = read("planned")
    assert sorted(jobs(choices)) == sorted(planned[KEYS].itertuples(index=False, name=None))
    primary = (
        pd.concat([references(), read("direct")], ignore_index=True)
        .query("panel=='primary'")
        .copy()
    )
    lookup = choices.set_index("day").km
    same = primary[primary.day.map(lookup) > 0]
    all_runs = pd.concat([primary, planned], ignore_index=True)
    sized = all_runs[all_runs.declared == all_runs.day.map(lookup)]
    assert all_runs.groupby("seed").sky.nunique().eq(1).all()
    assert all_runs.groupby(["seed", "declared"]).fingerprint.nunique().eq(1).all()
    assert all_runs.energy_error.between(0, 1e-6).all()
    assert all_runs.finish.eq(all_runs.outcome == "finished").all()
    assert all_runs.safe.eq((all_runs.finish == 1) & (all_runs.min_alt >= 300)).all()
    np.testing.assert_allclose(all_runs.km, all_runs.declared)
    assert len(choices) == 60 and choices.weather.sum() == 41 and (choices.km > 0).sum() == 24
    assert len(same) == len(sized) == 48 * 29 and len(primary) == 82 * 29
    keys = ["day", "seed", "name", "train_seed"]
    assert sorted(same[keys].itertuples(index=False, name=None)) == sorted(
        sized[keys].itertuples(index=False, name=None)
    )
    return {"weather": primary, "selected": same, "sized": sized}


def results():
    rows = []
    for panel, df in panels().items():
        flights = df.assign(panel=panel, credit=df.finish * df.declared)
        totals = summary(flights)
        assert totals.eval("finishes + landouts + timeouts == starts").all()
        km = flights.groupby(["name", "train_seed"], as_index=False).credit.sum()
        # Two simulator draws per offer. A declined date contributes zero to credit.
        totals = totals.merge(km, validate="one_to_one")
        totals["km_per_offer"] = totals.credit / 120
        rows.append(totals)
    return pd.concat(rows, ignore_index=True)


def plot(scores):
    g = scores.groupby(["name", "panel"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 7.7))
    fig.subplots_adjust(left=0.16, bottom=0.17, top=0.76, right=0.97, wspace=0.18)
    fig.text(
        0.034, 0.93, "Which gains come from choosing the day?", weight="bold", size=20, color=INK
    )
    fig.text(
        0.035,
        0.876,
        "Same 60 offered dates and two weather draws per launch. All pilots receive the same task. A declined date earns zero km.",
        color=MUTED,
        size=11,
    )
    styles = [
        ("weather", "Weather screen · 41 days, 60 km", "#9a5431", "o"),
        ("selected", "Stricter screen · 24 days, 60 km", "#455d8c", "s"),
        ("sized", "Same 24 days, 40–80 km", TEAL, "D"),
    ]
    y = np.arange(len(NAMES))
    for j, (key, title) in enumerate(
        [
            ("completion", "Finished · % of starts"),
            ("reserve", "Kept 300 m · % of starts"),
            ("km_per_offer", "Completed km per offer"),
        ]
    ):
        ax = axes[j]
        data = g[key].unstack().loc[list(NAMES)] * (1 if j == 2 else 100)
        for r in y:
            if r % 2 == 0:
                ax.axhspan(r - 0.49, r + 0.49, color="#f2f6f8", zorder=0)
        for i, (p, label, color, marker) in enumerate(styles):
            ax.scatter(
                data[p], y + (i - 1) * 0.19, c=color, marker=marker, s=32, label=label, zorder=3
            )
        ax.set_yticks(y, [LABELS[n] if not j else "" for n in NAMES])
        ax.tick_params(length=0, pad=8, colors=INK)
        ax.grid(axis="x", alpha=0.18)
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", weight="bold", pad=10, color=INK)
        ax.set_ylim(len(y) - 0.4, -0.6)
        ax.set_xlim(0, np.ceil(data.max().max() / 5) * 5 + 2)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.022, 0.857),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.035,
        0.061,
        "Comparing circles with squares isolates date selection. Comparing squares with diamonds isolates distance on the same dates.",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.028,
        "Exploratory simulator results. Packaged pilots use one checkpoint each. Other rows average three training seeds.",
        size=10,
        color=MUTED,
    )
    save(fig, "planning")


if __name__ == "__main__":
    df = results()
    df.to_csv(DOC / "planning.csv", index=False)
    plot(df)
    manifest()
    print(df.groupby(["name", "panel"]).completion.mean().unstack().round(3))
