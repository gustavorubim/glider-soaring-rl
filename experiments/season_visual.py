"""Plots from scored rows and sampled simulator states. No flight reruns."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cockpit_train import digest
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from season import OUT, REPORT
from season_report import manifest, read

INK = "#102e45"
SUB = "#47637b"
SEA = "#05796d"
LIGHT = "#7ecebe"
MIST = "#e8eff3"
ORANGE = "#c04d19"
LABELS = {
    "autonomous": "Autonomous PPO",
    "cockpit": "Cockpit SAC",
    "ppo": "PPO",
    "lstm": "Recurrent PPO",
    "manager": "PPO · 32 s",
    "sac": "SAC",
    "balanced": "SAC · balanced",
    "recovery": "SAC · recovery",
    "both": "SAC · both",
    "td3": "TD3",
    "direct_ppo": "Direct PPO",
    "direct_sac": "Direct SAC",
}


def save(fig, name):
    fig.savefig(REPORT / f"{name}.png", dpi=132, facecolor="white")
    plt.close(fig)


def grid():
    df = read("paired")
    fig = plt.figure(figsize=(12.3, 7.25))
    fig.text(0.032, 0.935, "How often did each pilot finish?", fontsize=21, weight="bold")
    fig.text(
        0.032,
        0.888,
        "Florida simulator    /    One flight per date and seed    /    Each column has its own denominator",
        color=SUB,
        fontsize=11,
    )
    fig.legend(
        handles=[
            Patch(color=SEA, label="Finished with 300 m reserve"),
            Patch(color=LIGHT, label="Finished below reserve"),
            Line2D(
                [], [], marker="o", ls="", mfc="white", mec=INK, label="Training seed finish rate"
            ),
        ],
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.022, 0.864),
        loc="upper left",
    )
    y = np.arange(len(LABELS)) + np.repeat([0, 0.55, 1.1], [2, 8, 2])
    for j, (key, title) in enumerate(
        [
            ("test", "Planned"),
            ("challenge", "Challenge"),
            ("stress", "Stress"),
            ("regression", "Legacy"),
        ]
    ):
        ax = fig.add_axes([0.185 + 0.177 * j, 0.098, 0.163, 0.63])
        z = df[df.panel == key]
        m = z.groupby("name").mean(numeric_only=True).loc[list(LABELS)]
        a = 100 * m.finishes / m.starts
        b = 100 * m.reserve_finishes / m.starts
        ax.set_title(
            f"{title}  ·  {int(m.starts.iloc[0])}", loc="left", weight="bold", pad=11, fontsize=11
        )
        for values, c in [(100, MIST), (a, LIGHT), (b, SEA)]:
            ax.barh(y, values, color=c, height=0.65)
        for i, k in enumerate(LABELS):
            s = z[z.name == k]
            if len(s) > 1:
                ax.scatter(
                    s.finishes / s.starts * 100,
                    [y[i]] * len(s),
                    s=16,
                    color="white",
                    edgecolor=INK,
                    lw=0.8,
                )
            ax.text(
                132, y[i], f"{a.loc[k]:.0f}%", va="center", ha="right", fontsize=9, weight="bold"
            )
            if j == 0:
                ax.text(
                    -7,
                    y[i],
                    LABELS[k],
                    va="center",
                    ha="right",
                    weight="bold" if i < 2 else "normal",
                )
            if j == 3:
                ax.text(
                    205,
                    y[i],
                    f"{df[(df.panel == 'test') & (df.name == k)].km_per_offer.mean():.1f}",
                    ha="right",
                    va="center",
                    fontsize=10,
                )
        for i in [1, 9]:
            ax.axhline(y[i] + 0.775, lw=0.8, color=MIST)
        ax.set(xlim=(-3, 137), ylim=(y[-1] + 0.6, -0.6))
        ax.axis("off")
    fig.text(0.965, 0.748, "km / offer", ha="right", weight="bold", fontsize=11)
    fig.text(
        0.032,
        0.043,
        "First two rows are frozen pilots. Other rows average three seeds on planned tasks and use the median validation seed elsewhere.",
        fontsize=9.6,
        color=SUB,
    )
    fig.text(
        0.032,
        0.018,
        "Distance credits only completed planned tasks and includes all 25 declines in the 60-date denominator.",
        fontsize=9.6,
        color=SUB,
    )
    save(fig, "scorecard")


def examples(other):
    df = read("test")
    reps = json.loads((REPORT / "representatives.json").read_text())
    ref = df[df.name.isin(["autonomous", other]) & (df.name.map(reps) == df.train_seed)]
    p = ref.pivot(index="day", columns="name", values="finish")
    km = ref.groupby("day").km.first()
    days = []
    for a, b in [(1, 1), (0, 1), (1, 0), (0, 0)]:
        sample = km.loc[p.index[(p.autonomous == a) & (p[other] == b)]].round(5)
        if len(sample):
            days.append((sample - sample.median()).abs().idxmin())
    return ref, days


def flights(other, label):
    df, days = examples(other)
    n = len(days)
    fig = plt.figure(figsize=(4 * n, 6.65))
    fig.text(0.038, 0.923, "Two pilots, the same sky", fontsize=20, weight="bold")
    fig.legend(
        handles=[
            Line2D([], [], c=INK, lw=2.4, label="Autonomous"),
            Line2D([], [], c=ORANGE, lw=2.4, label=label),
            Line2D([], [], c=SUB, ls="--", label="Declared course"),
        ],
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.029, 0.893),
        loc="upper left",
    )
    log = []
    for i, d in enumerate(days):
        left = (i + 0.15) / n
        width = 0.78 / n
        top = fig.add_axes([left, 0.45, width, 0.29])
        low = fig.add_axes([left, 0.145, width, 0.178])
        rows = df[df.day == d].set_index("name")
        title = f"{d[:4]}-{d[4:6]}-{d[6:]}   /   {rows.km.iloc[0]:.0f} km"
        fig.text(left, 0.78, title, fontsize=11, weight="bold")
        for j, (name, c) in enumerate([("autonomous", INK), (other, ORANGE)]):
            seed = int(rows.loc[name].train_seed)
            f = OUT / "traces" / f"{d}-{name}-{seed}.npz"
            with np.load(f) as track:
                route = track["route"][:, :2] / 1000
                radius = track["route"][-1, 2] / 1000
                x, y, z, _ = track["trace"].T
            r = rows.loc[name]
            log.append(
                dict(
                    day=d,
                    name=name,
                    seed=int(r.seed),
                    train_seed=seed,
                    outcome=r.outcome,
                    sha256=digest(f),
                )
            )
            if j == 0:
                top.add_patch(
                    plt.Circle(route[-1], radius, facecolor=LIGHT, edgecolor=SEA, alpha=0.32)
                )
                top.plot(*route.T, ls="--", c=SUB, marker="o", ms=5, mfc="white", lw=1)
                top.scatter(*route[0], marker="s", s=34, c=SEA, zorder=5)
            top.plot(x / 1000, y / 1000, lw=1.15, c=c, alpha=0.88)
            top.scatter(x[-1] / 1000, y[-1] / 1000, color=c, s=25, marker="x", zorder=6)
            low.plot(np.arange(len(z)) / 12, z, c=c, lw=1.22)
            result = {"finished": "finish", "landed_out": "floor exit", "timeout": "timeout"}[
                r.outcome
            ]
            fig.text(
                left,
                0.391 - 0.034 * j,
                f"{result}   /   {r.seconds / 60:.0f} min   /   min {r.min_alt:.0f} m",
                fontsize=9.4,
                color=c,
            )
        top.set_aspect("equal", "datalim")
        low.axhline(300, ls=":", c=SUB, lw=1)
        low.set_ylim(bottom=0)
        low.set_xlim(left=0)
        for ax in (top, low):
            ax.spines[:].set_visible(False)
            ax.set_facecolor("#f6f9fb")
            ax.set_axisbelow(True)
            ax.grid(lw=0.6, color="#dde7ee")
            ax.tick_params(length=0, colors=SUB, labelsize=8, pad=3)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.text(
        0.038,
        0.065,
        "Top   /   East and north in km. Green disk marks the 3 km finish cylinder. Crosses mark last samples.",
        color=SUB,
        fontsize=9.5,
    )
    fig.text(
        0.038,
        0.034,
        "Bottom   /   Height in metres against elapsed minutes. Dotted line marks the 300 m reserve.",
        color=SUB,
        fontsize=9.5,
    )
    save(fig, "flights" if other == "cockpit" else f"flights-{other}")
    return log


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK})
    grid()
    log = {
        name: flights(name, label)
        for name, label in [
            ("cockpit", "Cockpit"),
            ("both", "SAC · balanced replay + recovery"),
            ("lstm", "Recurrent PPO adjustment"),
        ]
    }
    (REPORT / "examples.json").write_text(json.dumps(log, indent=2) + "\n")
    manifest()
