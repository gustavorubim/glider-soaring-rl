"""Render paired task outcomes and trace comparisons from audited simulation rows."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cockpit_train import digest
from horizon_report import DOC, manifest, read
from horizon_train import OUT
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator

NAVY = "#122e43"
GRAY = "#526779"
TEAL = "#04766c"
MINT = "#85d4bf"
ORANGE = "#d64c17"
BLUE = "#305ca3"
MIST = "#edf3f7"
NAMES = {
    "autonomous": "Autonomous",
    "cockpit": "Cockpit",
    "short": "Recurrent · 1×",
    "long": "Recurrent · 4×",
    "fade": "4× + weakening",
}
COLORS = {"autonomous": NAVY, "long": BLUE, "fade": ORANGE}


def save(fig, name):
    fig.savefig(DOC / f"{name}.png", dpi=131, facecolor="white")
    plt.close(fig)


def scorecard():
    df = read("paired")
    fig = plt.figure(figsize=(12.5, 7.5))
    fig.text(0.04, 0.925, "Which changes held up across weather?", fontsize=20, weight="bold")
    fig.legend(
        handles=[
            Patch(color=TEAL, label="Finished with 300 m reserve"),
            Patch(color=MINT, label="Finished after dipping below 300 m"),
            Line2D([], [], marker="o", mfc="white", ls="", mec=NAVY, label="Seed finish rate"),
        ],
        ncol=3,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.897),
    )
    for j, (key, label) in enumerate(
        [
            ("test", "60 km"),
            ("deterioration", "Weaker or fading"),
            ("confirm", "Confirmation"),
            ("legacy", "Legacy"),
        ]
    ):
        ax = fig.add_axes([0.18 + 0.197 * j, 0.527, 0.18, 0.252])
        sub = df[df.panel == key]
        ax.set_title(
            f"{label}  /  {sub.starts.iloc[0]}", loc="left", weight="bold", pad=10, fontsize=11
        )
        for i, (n, title) in enumerate(NAMES.items()):
            g = sub[sub.name == n]
            v = 100 * g.finishes / g.starts
            b = 100 * g.reserve_finishes / g.starts
            for w, c in [(100, MIST), (v.mean(), MINT), (b.mean(), TEAL)]:
                ax.barh(i, w, height=0.55, color=c)
            if len(v) > 1:
                ax.scatter(
                    v, np.full(len(v), i), s=18, edgecolor=NAVY, facecolor="white", zorder=3, lw=0.9
                )
            if j == 0:
                ax.text(-6, i, title, ha="right", va="center", weight="bold" if i < 2 else "normal")
            ax.text(131, i, f"{v.mean():.0f}%", ha="right", va="center", weight="bold")
        ax.set(xlim=(-3, 135), ylim=(4.5, -0.5))
        ax.axis("off")
    fig.text(
        0.04,
        0.482,
        "All three seeds count in the first two panels. Confirmation and legacy use the median validation seed. Panels are scored separately.",
        fontsize=10,
        color=GRAY,
    )
    fig.text(0.04, 0.405, "Completed distance per offered date", fontsize=16, weight="bold")
    df = read("strategies")
    for i, n in enumerate(("autonomous", "cockpit")):
        ax = fig.add_axes([0.178 + 0.45 * i, 0.116, 0.32, 0.19])
        ax.set_title(NAMES[n], weight="bold", loc="left", fontsize=11)
        for j, (key, label) in enumerate(
            [
                ("fixed", "Fixed 60 km"),
                ("previous", "Previous rule"),
                ("regional", "Regional model"),
            ]
        ):
            r = df[(df.name == n) & (df.strategy == key)].iloc[0]
            c = [NAVY, GRAY, TEAL][j]
            ax.barh(j, r.km_per_offer, color=c, height=0.5)
            ax.text(-0.5, j, label, ha="right", va="center")
            ax.text(
                r.km_per_offer + 0.55,
                j,
                f"{r.km_per_offer:.1f} km",
                va="center",
                color=c,
                weight="bold",
            )
        ax.set(xlim=(0, df.km_per_offer.max() * 1.3), ylim=(2.5, -0.5))
        ax.axis("off")
    fig.text(
        0.04,
        0.05,
        "Each of the 60 test dates counts once. Declines, floor exits and timeouts earn zero kilometres.",
        color=GRAY,
    )
    save(fig, "scorecard")


def cases():
    reps = json.loads((DOC / "representatives.json").read_text())
    pred = read("predictions").query("km==60").set_index("day")
    records = []
    for panel, change in [
        ("test", "normal"),
        ("deterioration", "weaker"),
        ("deterioration", "decay"),
    ]:
        data = read(panel)
        df = data[(data.name.map(reps) == data.train_seed) & (data.change == change)]
        values = pred.loc[sorted(df.day.unique()), "mean_index"]
        d = (values - values.median()).abs().idxmin()
        records.append(df[df.day == d].set_index("name"))
    return records


def flights():
    fig = plt.figure(figsize=(13, 7.5))
    fig.text(0.04, 0.929, "Same 60 km task, three pilots", fontsize=20, weight="bold")
    fig.legend(
        handles=[Line2D([], [], c=c, lw=2.5, label=NAMES[k]) for k, c in COLORS.items()]
        + [Line2D([], [], ls="--", color=GRAY, label="Task")],
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.9),
    )
    examples = []
    for j, df in enumerate(cases()):
        day = df.iloc[0].day
        scenario = ["Normal", "Weaker lift", "Fading lift"][j]
        left = 0.06 + 0.315 * j
        fig.text(
            left,
            0.791,
            f"{scenario}    /    {day[:4]}-{day[4:6]}-{day[6:]}",
            fontsize=12,
            weight="bold",
        )
        top = fig.add_axes([left, 0.487, 0.268, 0.275])
        low = fig.add_axes([left, 0.138, 0.268, 0.184])
        for i, (n, c) in enumerate(COLORS.items()):
            r = df.loc[n]
            f = OUT / "traces" / f"{day}-{r.change}-60-{n}-{r.train_seed}.npz"
            with np.load(f) as z:
                route = z["route"] / 1000
                x, y, h, bank, v = z["trace"].T
            if i == 0:
                top.plot(*route[:, :2].T, ls="--", c=GRAY, marker="o", mfc="white", ms=4, lw=1)
                top.add_patch(Circle(route[-1, :2], route[-1, 2], fc=MINT, ec=TEAL, alpha=0.4))
            top.plot(x / 1000, y / 1000, c=c, lw=1.25, alpha=0.9)
            top.scatter(x[-1] / 1000, y[-1] / 1000, c=c, marker="x", zorder=5)
            low.plot(np.arange(len(h)) / 12, h, c=c, lw=1.3)
            outcome = {"finished": "finish", "landed_out": "floor exit", "timeout": "timeout"}[
                r.outcome
            ]
            fig.text(
                left,
                0.428 - i * 0.035,
                f"{outcome}   /   {r.seconds / 60:.0f} min   /   min {r.min_alt:.0f} m",
                color=c,
                fontsize=10,
            )
            examples.append(
                dict(
                    day=day,
                    name=n,
                    change=r.change,
                    seed=int(r.seed),
                    train_seed=int(r.train_seed),
                    outcome=r.outcome,
                    sha256=digest(f),
                )
            )
        top.set_aspect("equal", "datalim")
        low.axhline(300, color=GRAY, ls=":", lw=1)
        low.set(xlim=(0, None), ylim=(0, None))
        for ax in (top, low):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.set_facecolor("#f5f9fb")
            ax.grid(color="#dde8ed", lw=0.6)
            ax.tick_params(colors=GRAY, labelsize=8, length=0, pad=4)
            for a in (ax.xaxis, ax.yaxis):
                a.set_major_locator(MaxNLocator(4))
    fig.text(
        0.04,
        0.067,
        "Top   /   East and north in km. The circle marks the finish cylinder. Crosses mark the last samples.",
        color=GRAY,
    )
    fig.text(
        0.04,
        0.034,
        "Bottom   /   Altitude in metres against elapsed minutes. The dotted line marks 300 m.",
        color=GRAY,
    )
    (DOC / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    save(fig, "flights")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": NAVY, "axes.titlecolor": NAVY})
    scorecard()
    flights()
    manifest()
