"""Render the same sampled traces in the printed and interactive comparisons."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cockpit_train import digest
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from stride_report import flights, manifest
from stride_score import DOC, KEYS, NAMES, SEEDS, read, trace_path
from venture_replay import HTML
from venture_visual import INK, LIGHT, MUTED, TEAL, style

LABELS = dict(
    autonomous="Autonomous",
    cockpit="Cockpit",
    strategic="Strategic PPO",
    mixed="Mixed",
    predictive="Predictive",
    combined="Combined",
)
COLORS = dict(
    zip(NAMES, ("#253748", "#3b6eb5", "#c1531a", "#7055ab", "#008477", "#b33262"), strict=True)
)


def save(fig, name):
    fig.savefig(DOC / f"{name}.png", dpi=132, facecolor="white")
    plt.close(fig)


def overview():
    fig = plt.figure(figsize=(13, 8))
    fig.text(0.04, 0.93, "Do the new pilots finish more tasks?", size=21, weight="bold")
    fig.legend(
        handles=[
            Patch(color=TEAL, label="Finished and kept 300 m throughout"),
            Patch(color=LIGHT, label="Finished after dipping below 300 m"),
            Line2D(
                [], [], ls="", marker="o", mec=INK, mfc="white", label="Individual training seed"
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.031, 0.91),
        ncol=3,
        frameon=False,
    )
    df = read("paired")
    for j, (panel, title) in enumerate(
        [
            ("primary", "Regional · 82"),
            ("legacy", "Legacy · 24"),
            ("fading", "Fading · 22"),
            ("confirm", "Confirmation · 6"),
        ]
    ):
        ax = fig.add_axes([0.158 + j * 0.207, 0.515, 0.193, 0.28])
        ax.set_title(title, loc="left", size=12, weight="bold")
        for i, n in enumerate(NAMES):
            a = df[(df.panel == panel) & (df.name == n)]
            pct = a.completion * 100
            for width, c in [(100, "#eaf1f5"), (pct.mean(), LIGHT), (100 * a.reserve.mean(), TEAL)]:
                ax.barh(i, width, color=c, height=0.61)
            if len(a) > 1:
                ax.scatter(pct, np.full(len(a), i), ec=INK, fc="white", lw=1, s=20, zorder=4)
            if j == 0:
                ax.text(
                    -6, i, LABELS[n], va="center", ha="right", weight="bold" if i == 2 else "normal"
                )
            ax.text(137, i, f"{pct.mean():.1f}%", ha="right", va="center", weight="bold", size=9)
        ax.axhline(2.5, lw=0.8, c="#c9d8e0")
        ax.set(xlim=(-1, 138), ylim=(5.5, -0.5))
        ax.axis("off")
    fig.text(
        0.04,
        0.47,
        "All four PPO recipes use three seeds and the same training budget. Each panel counts distinct simulator starts per seed.",
        color=MUTED,
    )
    fig.text(0.04, 0.393, "Completion vs Strategic PPO", size=14, weight="bold")
    ax = fig.add_axes([0.156, 0.135, 0.284, 0.197])
    ci = read("intervals").query("reference=='strategic' and metric=='finish'").set_index("name")
    style(ax)
    ax.axvline(0, color=INK, lw=1)
    for i, n in enumerate(NAMES[3:]):
        r = ci.loc[n]
        ax.plot([100 * r.lower, 100 * r.upper], [i, i], c=COLORS[n], lw=2)
        ax.scatter([100 * r.delta], [i], color=COLORS[n], zorder=5)
    ax.set(yticks=range(3), yticklabels=[LABELS[n] for n in NAMES[3:]], ylim=(2.6, -0.6))
    fig.text(
        0.04, 0.056, "Percentage points, with paired 95% intervals by date.", size=10, color=MUTED
    )
    fig.text(0.513, 0.393, "Completed km per offered date", size=14, weight="bold")
    p = read("planners")
    for j, (k, title, color) in enumerate(
        [("fixed", "Fixed", INK), ("v2", "Horizon v2", MUTED), ("risk", "Risk-aware", TEAL)]
    ):
        ax = fig.add_axes([0.61 + 0.12 * j, 0.105, 0.112, 0.235])
        ax.set_title(title, size=10, loc="left", weight="bold")
        for i, n in enumerate(NAMES):
            km = p[(p.name == n) & (p.planner == k)].km_per_offer.item()
            ax.barh(i, km, color=color, height=0.6)
            ax.text(km + 0.7, i, f"{km:.1f}", va="center", size=9, weight="bold", color=color)
            if j == 0:
                ax.text(-1, i, LABELS[n], va="center", ha="right", size=9)
        ax.set(xlim=(0, 1.46 * p.km_per_offer.max()), ylim=(5.5, -0.5))
        ax.axis("off")
    fig.text(
        0.513,
        0.056,
        "All 60 dates count. Declines and unfinished tasks earn zero.",
        size=10,
        color=MUTED,
    )
    save(fig, "scorecard")


def examples():
    # The first training seed represents every recipe. Choose opposing cases, not a best pilot.
    all_runs = flights()
    rep = all_runs[all_runs.train_seed.isin([0, SEEDS[0]])]
    used = set()
    for panel, focus, direction, title in [
        ("primary", "predictive", 1, "Predictive cues"),
        ("primary", "predictive", -1, "Strategic control"),
        ("legacy", "mixed", 1, "Mixed training"),
        ("fading", "combined", 1, "Fading lift"),
    ]:
        df = rep[(rep.panel == panel) & ~rep.seed.isin(used)]
        x = df.pivot(index="seed", columns="name", values="finish")
        diff = direction * (x[focus] - x.strategic)
        seed = (10 * diff + x.std(axis=1)).idxmax()
        used.add(seed)
        rows = df[df.seed == seed].set_index("name", drop=False)
        assert rows.fingerprint.nunique() == 1
        yield title, focus, rows


def records():
    out = []
    for title, focus, df in examples():
        arms = []
        for n, c in COLORS.items():
            r = df.loc[n]
            f = trace_path(tuple(r[k] for k in KEYS))
            with np.load(f) as z:
                route = z["route"]
                t = z["trace"]
            t[:, 3] = np.degrees(t[:, 3])
            t[:, 4] *= 3.6
            arms.append(
                dict(
                    name=n,
                    label=LABELS[n],
                    c=c,
                    t=t.round().astype(int).tolist(),
                    end=int(r.seconds),
                    minimum=round(r.min_alt),
                    source=digest(f),
                    file=f.name,
                    out={"finished": "Finish", "landed_out": "Floor exit", "timeout": "Timeout"}[
                        r.outcome
                    ],
                )
            )
        out.append(
            dict(
                title=title,
                focus=focus,
                day=str(r.day),
                seed=int(r.seed),
                km=round(r.km, 1),
                route=route.tolist(),
                arms=arms,
                end=max(a["end"] for a in arms),
            )
        )
    return out


def replay(data):
    source = HTML.replace("Horizon", "Strategic PPO").replace("HORIZON", "STRATEGIC PPO")
    source = source.replace(
        "The privileged pilot has a 90-second preview of simulated thermal cores.",
        "All four PPO recipes use training seed 381000000. The control inputs come from simulated cockpit observations.",
    )
    assert "privileged" not in source
    (DOC / "replay.html").write_text(
        source.replace("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
    )
    slim = [
        {**r, "arms": [{k: v for k, v in a.items() if k != "t"} for a in r["arms"]]} for r in data
    ]
    (DOC / "examples.json").write_text(json.dumps(slim, indent=2) + "\n")


def tracks(data):
    fig = plt.figure(figsize=(14, 8.1))
    fig.text(0.04, 0.93, "Where the pilots took different paths", size=21, weight="bold")
    fig.legend(
        handles=[Line2D([], [], c=COLORS[n], lw=2.6, label=LABELS[n]) for n in NAMES]
        + [Line2D([], [], ls="--", color=MUTED, label="Task")],
        ncol=7,
        loc="upper left",
        bbox_to_anchor=(0.032, 0.907),
        frameon=False,
    )
    for j, case in enumerate(data):
        left = 0.05 + 0.24 * j
        fig.text(left, 0.805, case["title"], size=13, weight="bold")
        fig.text(left, 0.776, f"{case['km']:g} km   /   seed {case['seed']}", color=MUTED, size=9.5)
        top = fig.add_axes([left, 0.499, 0.197, 0.251])
        low = fig.add_axes([left, 0.15, 0.197, 0.197])
        route = np.array(case["route"]) / 1000
        top.plot(*route[:, :2].T, ls="--", color=MUTED, marker="o", ms=4, mfc="white", lw=1)
        top.add_patch(Circle(route[-1, :2], route[-1, 2], fc=LIGHT, ec=TEAL, alpha=0.35))
        subset = [
            a
            for a in case["arms"]
            if a["name"] in ("strategic", case["focus"], "cockpit" if j % 2 else "autonomous")
        ]
        for i, a in enumerate(subset):
            x, y, h, _, _ = np.array(a["t"]).T
            c = a["c"]
            top.plot(x / 1000, y / 1000, c=c, lw=1.35, alpha=0.88)
            top.scatter(x[-1] / 1000, y[-1] / 1000, c=c, marker="x", zorder=6, s=30)
            low.plot(np.arange(len(h)) / 12, h, c=c, lw=1.3)
            fig.text(
                left,
                0.44 - i * 0.032,
                f"{a['out']}   /   {a['end'] / 60:.0f} min   /   min {a['minimum']} m",
                color=c,
                size=9.5,
            )
        top.set_aspect("equal", "datalim")
        low.axhline(300, color=MUTED, ls=":", lw=1)
        low.set(ylim=(0, None), xlim=(0, None))
        for ax in (top, low):
            style(ax)
    fig.text(
        0.04,
        0.077,
        "Each column compares three pilots on the same task. Top panels show east and north in km. Crosses mark last samples. Circles mark finishes.",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.04,
        "Bottom panels show altitude in metres against elapsed minutes, with 300 m dotted. Scales vary by case. The replay includes all six pilots.",
        color=MUTED,
    )
    save(fig, "flights")


def dependence():
    names = {
        "autonomous": "Unchanged",
        "no_clouds": "No cloud map",
        "last_only": "Current frame only",
        "no_gross": "No gross climb",
        "no_netto": "No netto",
        "no_varios": "Neither vario",
        "polar_netto": "Netto from polar",
    }
    table = read("sensitivity").set_index("name")
    fig = plt.figure(figsize=(11.5, 5.8))
    fig.text(0.04, 0.89, "What does Autonomous rely on?", size=20, weight="bold")
    fig.text(
        0.04,
        0.829,
        "Same frozen PPO and 82 matched flights. Each row changes only what the pilot can observe.",
        color=MUTED,
    )
    fig.text(0.211, 0.745, "Finishes out of 82", weight="bold")
    fig.text(0.657, 0.745, "Change vs unchanged PPO", weight="bold")
    ax = fig.add_axes([0.21, 0.21, 0.345, 0.49])
    right = fig.add_axes([0.655, 0.21, 0.31, 0.49])
    style(right)
    right.axvline(0, color=INK, lw=1)
    for i, (k, title) in enumerate(names.items()):
        r = table.loc[k]
        for w, c in [(82, "#edf2f6"), (r.finishes, LIGHT), (r.reserve_finishes, TEAL)]:
            ax.barh(i, w, color=c, height=0.57)
        ax.text(-2, i, title, ha="right", va="center", weight="bold" if i == 0 else "normal")
        ax.text(84, i, f"{r.finishes:.0f}", va="center", weight="bold")
        right.plot([100 * r.lower, 100 * r.upper], [i, i], color=MUTED, lw=1.7)
        right.scatter([100 * r.delta], [i], color=INK, s=30, zorder=4)
    ax.axis("off")
    ax.set(xlim=(0, 90), ylim=(6.55, -0.55))
    right.set(yticks=[], ylim=(6.55, -0.55))
    fig.text(
        0.04,
        0.112,
        "Dark green shows finishes that kept 300 m throughout. Dots show percentage point changes with 95% date intervals.",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.058,
        "These are input sensitivity tests. The policy never trained to handle the missing readings.",
        size=10,
        color=MUTED,
    )
    save(fig, "instruments")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK})
    overview()
    dependence()
    data = records()
    replay(data)
    tracks(data)
    manifest()
