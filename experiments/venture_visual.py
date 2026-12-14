"""Compare physical outcomes and 5 s telemetry from the paired, audited flights."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cockpit_train import digest
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
from venture_replay import replay
from venture_report import DOC, KEYS, flights, manifest, read, selection
from venture_score import BUDGET, trace_path

INK = "#132e44"
TEAL = "#027463"
LIGHT = "#84d6c1"
MUTED = "#49657b"
ORANGE = "#c94c1a"
BLUE = "#315da8"
LABELS = {
    "autonomous": "Autonomous",
    "cockpit": "Cockpit",
    "one": "Recurrent · 1×",
    "recurrent": "Recurrent",
    "strategic": "Strategic",
    "terminal": "Recurrent · 4×",
    "oracle": "Privileged",
}
COLORS = {"autonomous": INK, "cockpit": BLUE, "strategic": TEAL, "oracle": ORANGE}


def save(fig, name):
    fig.savefig(DOC / f"{name}.png", dpi=132, facecolor="white")
    plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_facecolor("#f5f9fb")
    ax.grid(color="#dde8ed", lw=0.7)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=4)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MaxNLocator(4))


def scorecard():
    fig = plt.figure(figsize=(13, 8.2))
    fig.text(0.038, 0.931, "How often did each pilot finish?", size=20, weight="bold")
    fig.legend(
        handles=[
            Patch(color=TEAL, label="Kept 300 m throughout"),
            Patch(color=LIGHT, label="Finished after dipping below 300 m"),
            Line2D(
                [], [], ls="", marker="o", mec=INK, mfc="white", label="Individual training seed"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.03, 0.91),
        ncol=3,
        frameon=False,
    )
    choice = selection()["budget"]
    df = read("paired")
    pilots = ["autonomous", "cockpit", "one", "recurrent", "strategic", "oracle"]
    if choice["recurrent"] == BUDGET:
        pilots.remove("recurrent")
    for j, (k, title) in enumerate(
        [
            ("primary", "60 km"),
            ("fading", "Fading · 60 km"),
            ("shortened", "Fading · 40 km"),
            ("legacy", "Legacy"),
        ]
    ):
        ax = fig.add_axes([0.175 + j * 0.204, 0.545, 0.19, 0.25])
        sub = df[df.panel == k]
        ax.set_title(f"{title}   /   {sub.starts.iloc[0]}", loc="left", size=11, weight="bold")
        for i, n in enumerate(pilots):
            if j == 0:
                label = LABELS[n]
                if n in ("recurrent", "strategic"):
                    label += f" · {choice[n] / BUDGET:g}×"
                ax.text(-6, i, label, ha="right", va="center", weight="bold" if i < 2 else "normal")
            g = sub[sub.name == n]
            if g.empty:
                ax.text(0, i, "Not flown", va="center", color=MUTED)
                continue
            rate = 100 * g.finishes / g.starts
            for w, c in [
                (100, "#edf2f7"),
                (rate.mean(), LIGHT),
                (100 * (g.reserve_finishes / g.starts).mean(), TEAL),
            ]:
                ax.barh(i, w, height=0.62, color=c)
            if len(rate) > 1:
                ax.scatter(rate, [i] * len(rate), s=19, ec=INK, fc="white", lw=0.9, zorder=5)
            ax.text(134, i, f"{rate.mean():.1f}%", ha="right", va="center", weight="bold", size=9)
        ax.set(xlim=(-1, 136), ylim=(len(pilots) - 0.5, -0.5))
        ax.axis("off")
    fig.text(
        0.038,
        0.501,
        "The primary panel averages three training seeds. Other panels use the median validation seed. The privileged pilot sees future lift.",
        color=MUTED,
    )
    fig.text(0.038, 0.425, "Validation finishes by training budget", weight="bold", size=14)
    fig.text(0.526, 0.425, "Completed km per offered date", weight="bold", size=14)
    learn = read("learning")
    for j, (n, c) in enumerate([("recurrent", BLUE), ("strategic", TEAL)]):
        ax = fig.add_axes([0.065 + 0.22 * j, 0.125, 0.177, 0.222])
        ax.set_title(LABELS[n], loc="left", size=11, weight="bold")
        style(ax)
        data = learn[learn.name == n].pivot(index="budget", columns="train_seed", values="finishes")
        x = np.arange(len(data))
        ax.plot(x, data, color=c, alpha=0.27, lw=1)
        ax.plot(x, data.mean(axis=1), color=c, lw=2, marker="o", ms=4)
        idx = data.index.get_loc(choice[n])
        ax.scatter(idx, data.iloc[idx].mean(), s=123, ec=ORANGE, fc="none", lw=2, zorder=5)
        ax.set(ylim=(-0.3, 7.3), xlim=(-0.24, 3.24), yticks=[0, 2, 4, 6, 7])
        ax.set_xticks(x, ["½×", "1×", "2×", "4×"])
    plans = read("planners")
    for j, n in enumerate(("autonomous", "cockpit")):
        ax = fig.add_axes([0.62, 0.263 - 0.148 * j, 0.32, 0.108])
        ax.set_title(LABELS[n], loc="left", size=11, weight="bold", pad=3)
        sub = plans[plans.name == n].set_index("planner")
        for i, (k, title, c) in enumerate(
            [("fixed", "Fixed 60 km", INK), ("v1", "Horizon v1", MUTED), ("v2", "Horizon v2", TEAL)]
        ):
            km = sub.loc[k, "km_per_offer"]
            ax.barh(i, km, color=c, height=0.56)
            ax.text(-1, i, title, ha="right", va="center", size=9)
            ax.text(km + 0.7, i, f"{km:.2f}", va="center", color=c, weight="bold", size=9)
        ax.set(xlim=(0, plans.km_per_offer.max() * 1.19), ylim=(2.5, -0.5))
        ax.axis("off")
    fig.text(0.038, 0.052, "Thin lines show seeds. Rings mark the chosen budgets.", color=MUTED)
    fig.text(0.526, 0.052, "All 60 dates count. Declines and failures earn zero km.", color=MUTED)
    save(fig, "scorecard")


def cases():
    def group(panel):
        df = flights(panel)
        reps = {
            "autonomous": 0,
            "cockpit": 0,
            "oracle": 0,
            "strategic": selection()["seed"]["strategic"],
            "one": selection()["seed"]["one"],
        }
        if selection()["budget"]["recurrent"] != BUDGET:
            reps["recurrent"] = selection()["seed"]["recurrent"]
        return df[df.name.map(reps) == df.train_seed]

    p = group("primary")
    f = group("fading")
    x = p.pivot(index="seed", columns="name", values="finish")
    witness = (x.oracle - x[["autonomous", "cockpit"]].max(axis=1)).idxmax()
    rest = x.drop(witness)
    strategy = (rest.strategic - rest.autonomous).abs().idxmax()
    y = f.pivot(index="seed", columns=["declared", "name"], values="finish")
    shorter = (y[40] - y[60])[list(COLORS)].sum(axis=1).idxmax()
    for df, s, km, title in [
        (p, witness, 60, "Future lift"),
        (p, strategy, 60, "Pilot choice"),
        (f, shorter, 60, "Fading · 60 km"),
        (f, shorter, 40, "Fading · 40 km"),
    ]:
        yield df[(df.seed == s) & (df.declared == km)].set_index("name", drop=False), title


def tracks():
    fig = plt.figure(figsize=(14, 8.3))
    fig.text(0.036, 0.931, "Four pilots in the same simulated weather", size=20, weight="bold")
    fig.legend(
        handles=[Line2D([], [], c=c, lw=2.5, label=LABELS[k]) for k, c in COLORS.items()]
        + [Line2D([], [], ls="--", color=MUTED, label="Task")],
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.91),
        frameon=False,
    )
    examples = []
    profiles = []
    for j, (df, title) in enumerate(cases()):
        assert df.fingerprint.nunique() == 1
        day = df.iloc[0].day
        left = 0.05 + 0.24 * j
        fig.text(left, 0.813, title, size=13, weight="bold")
        fig.text(
            left,
            0.784,
            f"{day[:4]}-{day[4:6]}-{day[6:]}    /    {df.iloc[0].seed}",
            color=MUTED,
            size=9,
        )
        top = fig.add_axes([left, 0.506, 0.195, 0.251])
        low = fig.add_axes([left, 0.151, 0.195, 0.172])
        profiles.append(low)
        for i, (n, c) in enumerate(COLORS.items()):
            r = df.loc[n]
            path = trace_path(tuple(r[k] for k in KEYS))
            with np.load(path) as z:
                route = z["route"] / 1000
                x, y, h, _, _ = z["trace"].T
            if i == 0:
                top.plot(*route[:, :2].T, ls="--", color=MUTED, marker="o", ms=4, mfc="white", lw=1)
                top.add_patch(Circle(route[-1, :2], route[-1, 2], fc=LIGHT, ec=TEAL, alpha=0.4))
            top.plot(x / 1000, y / 1000, c=c, lw=1.2, alpha=0.9)
            top.scatter(x[-1] / 1000, y[-1] / 1000, c=c, marker="x", zorder=6, s=28)
            low.plot(np.arange(len(h)) / 12, h, c=c, lw=1.25)
            outcome = {"finished": "finish", "landed_out": "floor exit", "timeout": "timeout"}[
                r.outcome
            ]
            fig.text(
                left,
                0.451 - i * 0.032,
                f"{outcome}   /   {r.seconds / 60:.0f} min   /   min {r.min_alt:.0f} m",
                color=c,
                size=9.4,
            )
            examples.append(dict(file=path.name, sha256=digest(path), outcome=r.outcome))
        top.set_aspect("equal", "datalim")
        low.axhline(300, color=MUTED, ls=":", lw=1)
        for ax in (top, low):
            style(ax)
    height = max(ax.get_ylim()[1] for ax in profiles)
    end = max(ax.get_xlim()[1] for ax in profiles)
    for ax in profiles:
        ax.set(ylim=(0, height), xlim=(0, end))
    fig.text(
        0.036,
        0.075,
        "Tracks show east and north in km. Circles mark the finish. Crosses mark the last 5 s samples. Altitude in metres is plotted against minutes, with 300 m dotted.",
        color=MUTED,
        size=9.8,
    )
    fig.text(
        0.036,
        0.04,
        "Illustrative cases selected for differences. Both normal tasks are 60 km. Only the declaration changes between the two fading tasks.",
        color=MUTED,
        size=9.8,
    )
    (DOC / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    save(fig, "flights")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK})
    scorecard()
    tracks()
    budget = selection()["budget"]
    colors = dict(COLORS, one="#8351a8")
    if budget["recurrent"] != BUDGET:
        colors["recurrent"] = "#ae305e"
    labels = dict(LABELS, recurrent=f"Recurrent · {budget['recurrent'] / BUDGET:g}×")
    replay(cases(), colors, labels)
    manifest()
