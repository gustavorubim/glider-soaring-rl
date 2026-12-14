"""Evaluate conditional wind-profile ensembles on unobserved Tampa dates."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from soaring_rl.envs.observed_wind import catalogue
from soaring_rl.envs.realism import HELD_FLIGHT_DAYS, wind_fit
from soaring_rl.envs.wind_model import WindModel

REPORT = Path(__file__).resolve().parents[1] / "docs/realism"


def reference(heights, observed):
    """Log profile from either anchor or linear interpolation between anchors."""
    z = np.asarray(heights)
    if len(observed) == 2:
        t = np.minimum(1.0, z / 1000.0)
        return (1 - t[:, None]) * observed[0] + t[:, None] * observed[1000]
    anchor, uv = next(iter(observed.items()))
    # Treat the station-level vector as a 10 m surface reading.
    ref = WindModel.SURFACE_ROUGHNESS
    scale = np.clip(np.log(np.maximum(z, 10) / ref) / WindModel._LOG_REF, 0.5, 3.0)
    return scale[:, None] * uv / scale[z == anchor][0]


def evaluate():
    z, groups = catalogue()
    rows = []
    for anchors, name in [
        ((0,), "surface"),
        ((750,), "750 m"),
        ((1000,), "1000 m"),
        ((0, 1000), "both"),
    ]:
        fit = wind_fit(anchors)
        valid = (z >= 150) & ~np.isin(z, anchors)
        for split in ("development", "transfer"):
            for day, truth in groups[split]:
                observed = {h: truth[z == h][0] for h in anchors}
                expected = fit.mean(observed)[valid]
                control = reference(z, observed)[valid]
                ensemble = expected + fit.errors[:, valid]
                truth = truth[valid]
                lo, hi = np.quantile(ensemble, [0.1, 0.9], axis=0)
                event = np.linalg.norm(truth, axis=1) > 8
                probabilities = (np.linalg.norm(ensemble, axis=2) > 8).mean(0)
                rows.append(
                    dict(
                        split=split,
                        anchors=name,
                        date=day,
                        bins=int(valid.sum()),
                        reference_mse=np.mean(np.sum((control - truth) ** 2, axis=1)),
                        learned_mse=np.mean(np.sum((expected - truth) ** 2, axis=1)),
                        coverage=np.mean((lo <= truth) & (truth <= hi)),
                        width=np.mean(hi - lo),
                        brier=np.mean((probabilities - event) ** 2),
                    )
                )
    return pd.DataFrame(rows)


def summarize(df):
    rng = np.random.default_rng(182220008)
    records = []
    for (split, name), g in df.groupby(["split", "anchors"], sort=False):
        rmse = np.sqrt(g[["reference_mse", "learned_mse"]].mean())
        mse = g[["reference_mse", "learned_mse"]].to_numpy()
        samples = rng.integers(len(g), size=(5000, len(g)))
        bootstrap = np.sqrt(mse[samples].mean(axis=1))
        lo, hi = np.quantile(bootstrap[:, 1] - bootstrap[:, 0], [0.025, 0.975])
        records.append(
            dict(
                split=split,
                anchors=name,
                days=len(g),
                reference_rmse=rmse.reference_mse,
                fitted_rmse=rmse.learned_mse,
                delta_lo=lo,
                delta_hi=hi,
                coverage=g.coverage.mean(),
                width=g.width.mean(),
                brier=g.brier.mean(),
            )
        )
    return pd.DataFrame(records)


def plot(summary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    z, groups = catalogue()
    g = summary[summary.split == "transfer"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.4))
    fig.subplots_adjust(top=0.76, bottom=0.24, wspace=0.33, left=0.12, right=0.97)
    fig.text(
        0.046, 0.9, "Reconstructing the wind above Tampa", color="#13344a", size=19, weight="bold"
    )
    fig.text(
        0.046,
        0.833,
        f"{len(groups['transfer'])} held-out sounding days   /   predictions use only the selected height anchors",
        color="#315971",
        size=11,
    )
    x = np.arange(len(g))
    for off, key, label, c in [
        (-0.17, "reference_rmse", "Reference", "#657c92"),
        (0.17, "fitted_rmse", "Fitted mean", "#007466"),
    ]:
        bars = a.bar(x + off, g[key], 0.32, label=label, color=c)
        a.bar_label(bars, fmt="%.2f", padding=3, color=c, fontsize=10)
    a.set_xticks(x, ["Surface", "750 m", "1,000 m", "Surface\n+ 1 km"])
    a.set_ylabel("Vector RMSE (m/s)")
    a.set_ylim(0, g.reference_rmse.max() * 1.35)
    a.legend(frameon=False, ncols=2, loc="upper right", fontsize=9)
    a.yaxis.set_major_locator(MaxNLocator(nbins=6))
    # Show the day closest to the median transfer error for the surface model.
    fit = wind_fit((0,))
    losses = [
        np.mean((truth[1:] - fit.mean({0: truth[0]})[1:]) ** 2) for day, truth in groups["transfer"]
    ]
    day, truth = groups["transfer"][int(np.argsort(losses)[len(losses) // 2])]
    anchor = {0: truth[0]}
    mean = fit.mean(anchor)
    lo, hi = np.quantile(mean + fit.errors, [0.1, 0.9], axis=0)
    b.fill_betweenx(z, lo[:, 0], hi[:, 0], color="#d3eee8", label="80% interval")
    b.plot(mean[:, 0], z, color="#007466", lw=2, label="Fitted mean")
    b.plot(truth[:, 0], z, color="#13344a", marker=".", lw=2, label="Observed")
    b.set_xlabel("Eastward wind (m/s)")
    b.set_ylabel("Height above ground (m)")
    b.set_title(f"Surface only   /   {day}", color="#13344a", size=11)
    b.legend(frameon=False, fontsize=9)
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.text(
        0.046,
        0.060,
        "Reference uses a log profile for a single anchor and linear interpolation with both. Lower RMSE is better.",
        color="#315971",
        size=10,
    )
    fig.savefig(REPORT / "wind.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True, parents=True)
    raw = evaluate()
    raw.to_csv(REPORT / "wind-days.csv", index=False)
    summary = summarize(raw)
    summary.to_csv(REPORT / "wind-summary.csv", index=False)
    split = catalogue()[1]
    dates = {
        name: [d for d, _ in rows if d not in HELD_FLIGHT_DAYS] for name, rows in split.items()
    }
    (REPORT / "sounding-splits.json").write_text(json.dumps(dates, indent=2) + "\n")
    plot(summary)
    print(summary.to_string(index=False))
