"""Compare the scored routes on common axes, without interpolating missing flights."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from day_report import panel, read
from day_train import METHODS
from day_world import OUT, REPORT

INK = "#162c40"
MUTED = "#49657a"
GREEN = "#027b72"
ORANGE = "#bd501e"
BLUE = "#275fb7"
PAPER = "#f5f8fa"
LABELS = dict(
    auto="Autonomous",
    ppo="PPO",
    lstm="LSTM PPO",
    sac="SAC",
    td3="TD3",
    balanced="SAC + replay mix",
    recovery="SAC + low starts",
    both="SAC + mix + low starts",
    manager="PPO manager",
    oracle="Privileged",
)
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cfdae1",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 16,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
    }
)


def title(fig, text, detail):
    fig.text(0.047, 0.942, text, fontsize=21, weight="bold")
    fig.text(0.047, 0.888, detail, fontsize=12, color=MUTED)


def scorecard():
    df = read("paired")
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    fig.subplots_adjust(left=0.17, right=0.966, bottom=0.17, top=0.77, wspace=0.19)
    title(
        fig,
        "Can the new controllers finish more tasks?",
        "Same starts within each panel   /   Teal counts finishes that kept 300 m throughout   /   Blue adds finishes that dipped below",
    )
    for col, (ax, group, heading, n) in enumerate(
        zip(
            axes,
            ["test", "legacy", "compact"],
            ["Forecast days  ·  48 starts", "Original families  ·  48", "Compact sky  ·  24"],
            [48, 48, 24],
        )
    ):
        names = ["auto", *METHODS, "oracle"]
        y = np.arange(len(names))
        cut = df[df.panel == group]
        ax.set(
            yticks=y,
            yticklabels=[LABELS[k] if not col else "" for k in names],
            ylim=(9.65, -0.7),
            xlim=(0, n * 1.12),
            xticks=np.linspace(0, n, 5),
        )
        ax.set_title(heading, fontsize=13)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce6eb")
        base = cut[cut.arm == "auto"].finish.iloc[0]
        ax.axvline(base, linestyle="--", lw=1.2, color=MUTED)
        for i, name in enumerate(names):
            rows = cut[cut.arm == name]
            if rows.empty:
                ax.text(1, i, "Not flown", fontsize=9, va="center", color=MUTED)
                continue
            f = rows.finish.mean()
            ax.barh(i, f, height=0.49, color=BLUE)
            ax.barh(i, rows.reserve.mean(), height=0.49, color=GREEN)
            if len(rows) > 1:
                ax.scatter(
                    rows.finish,
                    np.arange(3) * 0.14 + i - 0.14,
                    s=32,
                    color="white",
                    edgecolor=INK,
                    zorder=4,
                )
            ax.text(
                max(f, rows.finish.max()) + 0.035 * n,
                i,
                f"{f:.1f}" if len(rows) > 1 else f"{f:.0f}",
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=1),
                va="center",
                fontsize=10,
                weight="bold",
            )
    fig.text(
        0.048,
        0.07,
        "Forecast bars average three trained pilots per method. Dots show their finishes. The other panels use the median validation seed.",
        color=MUTED,
    )
    fig.text(
        0.048,
        0.034,
        "The dashed line marks the frozen pilot. The privileged pilot sees future thermal positions and is excluded from promotion.",
        color=MUTED,
    )
    fig.savefig(REPORT / "scorecard.png", dpi=150)
    plt.close(fig)


def planning():
    plans = read("plans").query("split=='test'").set_index("method")
    choices = ["long", "short", "late_long", "late_short", "distance", "selective", "cautious"]
    labels = [
        "18 UTC  ·  60 km",
        "18 UTC  ·  33 km",
        "19 UTC  ·  60 km",
        "19 UTC  ·  33 km",
        "Max expected km",
        "75% cutoff",
        "90% cutoff",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw=dict(width_ratios=[1.45, 1]))
    fig.subplots_adjust(left=0.20, right=0.94, top=0.755, bottom=0.18, wspace=0.21)
    title(
        fig,
        "The task changes what success looks like",
        "One frozen autonomous pilot   /   24 opportunities on two test dates   /   Declines and unfinished courses earn zero kilometres",
    )
    for i, ax in enumerate(axes):
        ax.set_title(["Results per 24 offers", "Completed km per offer"][i])
        ax.set(ylim=(6.6, -0.65), yticks=range(7), yticklabels=labels if not i else [""] * 7)
        ax.tick_params(length=0, pad=9)
        ax.axhline(3.5, color="#c2d2dd")
        for j, method in enumerate(choices):
            r = plans.loc[method]
            if i:
                ax.barh(j, r.km, color=BLUE, height=0.57)
                ax.text(r.km + 0.7, j, f"{r.km:.1f}", va="center", weight="bold")
                ax.set_xlim(0, 37)
            else:
                counts = [r.reserve, r.finishes - r.reserve, r.floor + r.timeout, 24 - r.launch]
                start = 0
                for k, (number, color, name) in enumerate(
                    zip(
                        counts,
                        [GREEN, BLUE, ORANGE, "#d3dfe6"],
                        ["Reserve finish", "Other finish", "Floor exit", "Declined"],
                    )
                ):
                    ax.barh(
                        j,
                        number,
                        left=start,
                        color=color,
                        height=0.62,
                        label=name if j == 0 else None,
                    )
                    if number:
                        ax.text(
                            start + number / 2,
                            j,
                            str(int(number)),
                            ha="center",
                            va="center",
                            weight="bold",
                            color=INK if k == 3 else "white",
                            fontsize=10,
                        )
                    start += number
                ax.set(xticks=range(0, 25, 6), xlim=(0, 24))
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.42, -0.09), ncol=4, frameon=False)
    fig.savefig(REPORT / "planning.png", dpi=150)
    plt.close(fig)


def flights():
    data = panel("test")
    picks = json.loads((REPORT / "representatives.json").read_text())
    picks["oracle"] = 0
    top = (
        read("paired")
        .query("panel=='test' and arm in @METHODS")
        .groupby("arm")[["finish", "reserve"]]
        .mean()
        .sort_values(["reserve", "finish"], ascending=False)
        .index[0]
    )
    focus = ["auto", top, "oracle"]
    selected = data[data.arm.isin(focus) & (data.arm.map(picks) == data.train_seed)]
    table = selected.pivot(index=["seed", "distance"], columns="arm", values="finish")
    # First disagreement in each direction by longest declaration then seed.
    examples = []
    for outcome in (0, 1):
        g = table[(table.auto == outcome) & (table[top] != outcome)]
        if g.empty:
            g = table[(table.auto == outcome) & (table.oracle != outcome)]
        examples.append(
            g.reset_index().sort_values(["distance", "seed"], ascending=[False, True]).iloc[0]
        )
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.105, hspace=0.58, wspace=0.12)
    title(
        fig,
        "Two disagreements on identical air and routes",
        f"Each row is one launch   /   {LABELS[top]} uses its median validation seed   /   Flight paths sampled every five seconds",
    )
    record = []
    for j, ex in enumerate(examples):
        rows = selected[(selected.seed == ex.seed) & (selected.distance == ex.distance)].set_index(
            "arm"
        )
        flights = []
        for name in focus:
            r = rows.loc[name]
            key = f"{r.seed}-18-{r.distance}-{name}-{r.train_seed}"
            with np.load(OUT / (key + ".npz")) as file:
                t = file["trace"]
                route = file["route"][:, :2] / 1000
            flights.append(t)
            record.append(dict(case=key, arm=name, fingerprint=r.fingerprint, outcome=r.outcome))
        cloud = np.vstack([route, *[t[:, :2] / 1000 for t in flights]])
        center = (cloud.min(axis=0) + cloud.max(axis=0)) / 2
        span = max(4, np.ptp(cloud[:, 0]) * 0.55, np.ptp(cloud[:, 1]) * 0.86)
        for ax, name, t, color in zip(axes[j], focus, flights, [INK, BLUE, GREEN]):
            r = rows.loc[name]
            x, y = t[:, :2].T / 1000
            ax.set(
                xlim=center[0] + np.array([-span, span]),
                ylim=center[1] + np.array([-span, span]) * 0.64,
                aspect="equal",
            )
            ax.grid(color="#dce6eb", lw=0.65)
            ax.set_axisbelow(True)
            ax.plot(*route.T, "o--", lw=1.2, ms=5, color="#8da1af")
            ax.plot(x, y, color=color, lw=1.25)
            ax.scatter(
                x[-1],
                y[-1],
                marker="o" if r.finish else "X",
                s=72,
                c=GREEN if r.finish else ORANGE,
                edgecolor="white",
                zorder=5,
            )
            ax.set_title(
                LABELS[name] + "    /    " + ("Finished" if r.finish else "Floor exit"),
                fontsize=12,
                pad=7,
            )
            ax.set_xlabel(
                f"{r.seconds / 60:.0f} min    ·    {r.circle_s / 60:.0f} min circling    ·    {r.min_alt:.0f} m low",
                fontsize=10,
            )
            if name == "auto":
                ax.set_ylabel(f"{r.distance} km    /    {r.seed}", weight="bold")
    fig.text(
        0.055,
        0.034,
        "East and north in km. Dashes connect the declared turnpoints. These examples show a win and a loss for the same trained pilot.",
        color=MUTED,
    )
    fig.savefig(REPORT / "flights.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(record).to_csv(REPORT / "examples.csv", index=False)


if __name__ == "__main__":
    scorecard()
    planning()
    flights()
