"""Scorecard, intervention matrix, sampled paths and a synchronized offline flight replay."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from altair_report import NAMES, flights, manifest
from altair_score import DOC, KEYS, REFS, SEEDS, TESTS, read, trace_path
from cockpit_train import digest
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from stride_score import trace_path as archived
from venture_replay import HTML
from venture_visual import INK, LIGHT, MUTED, TEAL, style

LABELS = dict(
    zip(
        NAMES,
        (
            "Autonomous",
            "Cockpit SAC",
            "Strategic PPO",
            "Mixed PPO",
            "Basic",
            "Polar netto",
            "Instruments",
            "Integrated",
            "Width 128",
            "Width 256",
            "Width 512",
        ),
        strict=True,
    )
)
COLORS = dict(
    zip(
        NAMES,
        (
            "#142f46",
            "#2f63aa",
            "#bf5116",
            "#79509c",
            "#427abe",
            "#00745a",
            "#b53861",
            "#007d92",
            "#a86b00",
            "#506494",
            "#90344f",
        ),
        strict=True,
    )
)


def save(fig, name):
    fig.savefig(DOC / f"{name}.png", dpi=133, facecolor="white")
    plt.close(fig)


def overview():
    df = read("paired")
    fig = plt.figure(figsize=(13.6, 8.8))
    fig.text(0.038, 0.93, "Which pilots brought the glider home?", size=21, weight="bold")
    fig.legend(
        handles=[
            Patch(color=TEAL, label="Kept 300 m throughout"),
            Patch(color=LIGHT, label="Finished after dipping below 300 m"),
            Line2D([], [], ls="", mec=INK, mfc="white", marker="o", label="Training seed"),
        ],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.905),
        frameon=False,
    )
    for j, (k, title) in enumerate(
        [
            ("primary", "Regional · 82"),
            ("legacy", "Legacy · 24"),
            ("confirm", "Confirm · 6"),
            ("fading", "Fading · 22"),
            ("joint", "All shifts · 11"),
        ]
    ):
        ax = fig.add_axes([0.16 + 0.165 * j, 0.238, 0.153, 0.548])
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=10)
        for i, n in enumerate(NAMES):
            g = df[(df.panel == k) & (df.name == n)]
            pct = 100 * g.completion
            for val, c in [(100, "#eaf1f5"), (pct.mean(), LIGHT), (100 * g.reserve.mean(), TEAL)]:
                ax.barh(i, val, color=c, height=0.55)
            if len(g) > 1:
                ax.scatter(pct, [i] * len(pct), ec=INK, fc="white", s=19, lw=0.9, zorder=4)
            if not j:
                ax.text(
                    -7,
                    i,
                    LABELS[n],
                    ha="right",
                    va="center",
                    weight="bold" if n in ("autonomous", "basic", "medium") else "normal",
                )
            ax.text(146, i, f"{pct.mean():.1f}%", ha="right", va="center", size=9.3, weight="bold")
        for y in (3.5, 7.5):
            ax.axhline(y, color="#bdcbd3", lw=1)
        ax.set(xlim=(-2, 147), ylim=(10.55, -0.55))
        ax.axis("off")
    fig.text(0.04, 0.166, "Controls", weight="bold", size=12)
    fig.text(0.245, 0.166, "Direct PPO", weight="bold", size=12)
    fig.text(0.63, 0.166, "Width study", weight="bold", size=12)
    for left, lines in [
        (0.04, ["Two packaged pilots and", "two strategic managers."]),
        (
            0.245,
            [
                "Basic continues Autonomous. Polar replaces netto.",
                "Instruments adds cockpit features. Integrated does both.",
            ],
        ),
        (
            0.63,
            [
                "Three sizes learn from identical demonstrations",
                "before the same PPO budget. Compare with 256.",
            ],
        ),
    ]:
        for i, line in enumerate(lines):
            fig.text(left, 0.126 - 0.032 * i, line, color=MUTED, size=10)
    fig.text(
        0.04,
        0.038,
        "Each heading gives starts per pilot and seed. The two packaged pilots use one frozen checkpoint each. All other rows average three training seeds.",
        color=MUTED,
        size=10,
    )
    save(fig, "scorecard")


def robustness():
    df = read("effects").query("metric=='finish'")
    fig = plt.figure(figsize=(12.8, 7.9))
    fig.text(
        0.04, 0.921, "How sensitive is each pilot to simulator changes?", weight="bold", size=19
    )
    fig.text(
        0.04,
        0.868,
        "Change in completion, percentage points, relative to the same 11 unmodified tasks. A negative value means fewer finishes.",
        color=MUTED,
    )
    ax = fig.add_axes([0.2, 0.165, 0.765, 0.61])
    names = ["Noise + bias", "Delay", "Clouds", "Thermals", "Drag", "All shifts"]
    matrix = (
        df.pivot(index="name", columns="stress", values="delta")
        .loc[list(NAMES), list(TESTS)]
        .to_numpy()
        * 100
    )
    cm = LinearSegmentedColormap.from_list(
        "shifts", ["#9b3027", "#e68756", "#f3f6f8", "#68c6ad", "#00655b"]
    )
    extent = max(15, np.abs(matrix).max())
    ax.imshow(matrix, cmap=cm, aspect="auto", vmin=-extent, vmax=extent)
    for i, n in enumerate(NAMES):
        for j, value in enumerate(matrix[i]):
            ax.text(
                j,
                i,
                f"{value:+.1f}" if abs(value) > 0.001 else "0",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.7 * extent else INK,
                weight="bold",
            )
    ax.set(
        xticks=range(6),
        xticklabels=names,
        yticks=range(len(NAMES)),
        yticklabels=[LABELS[n] for n in NAMES],
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    for i in [3.5, 7.5]:
        ax.axhline(i, lw=2, c="white")
    ax.axvline(4.5, lw=2, c="white")
    fig.text(
        0.04,
        0.088,
        "Each column changes one input or physical assumption. The last applies all five together. The same seed fixes the changes for every pilot.",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.049,
        "This small stress panel is descriptive. One flight moves a packaged pilot by 9.1 points and a three-seed recipe by 3.0 points.",
        color=MUTED,
    )
    save(fig, "robustness")


def records():
    df = flights()
    df = df[df.train_seed.isin([0, 381000000, SEEDS[0]])]
    used = set()
    cases = []
    for title, panel, visible in [
        ("Polar netto", "primary", ["autonomous", "basic", "polar"]),
        ("Cockpit inputs", "primary", ["autonomous", "basic", "instruments"]),
        ("Network width", "primary", ["small", "medium", "large"]),
        ("All shifts", "joint", ["autonomous", "integrated", "mixed"]),
    ]:
        sub = df[(df.panel == panel) & ~df.seed.isin(used)]
        flags = sub.pivot(index="seed", columns="name", values="finish")
        full = sub.pivot(index="seed", columns="name", values="safe")
        metric = (
            10 * (flags[visible[1]] - flags[visible[2]]).abs()
            + flags[visible].std(axis=1)
            + 0.2 * full[visible].std(axis=1)
        )
        seed = metric.idxmax()
        used.add(seed)
        rows = sub[sub.seed == seed].set_index("name", drop=False)
        assert rows.fingerprint.nunique() == 1
        arms = []
        for n in NAMES:
            r = rows.loc[n]
            source = archived if panel == "primary" and n in REFS else trace_path
            f = source(tuple(r[k] for k in KEYS))
            with np.load(f) as z:
                t = z["trace"].copy()
                route = z["route"]
            assert 0 < r.seconds - 5 * (len(t) - 1) <= 5
            t[:, 3] = np.degrees(t[:, 3])
            t[:, 4] *= 3.6
            arms.append(
                dict(
                    name=n,
                    label=LABELS[n],
                    source=digest(f),
                    file=f.name,
                    c=COLORS[n],
                    visible=n in visible,
                    t=t.round().astype(int).tolist(),
                    minimum=round(r.min_alt),
                    end=int(r.seconds),
                    out={"finished": "Finish", "landed_out": "Floor exit", "timeout": "Timeout"}[
                        r.outcome
                    ],
                )
            )
        cases.append(
            dict(
                title=title,
                day=r.day,
                seed=int(seed),
                km=60,
                route=route.tolist(),
                arms=arms,
                end=max(a["end"] for a in arms),
            )
        )
    return cases


def replay(cases):
    edits = [
        ("Horizon", "Direct PPO"),
        ("HORIZON", "DIRECT PPO"),
        (
            "The privileged pilot has a 90-second preview of simulated thermal cores.",
            "The three visible pilots match the printed comparison. Each training recipe uses its first seed.",
        ),
        ('" checked>', '" ' + "'+(p.visible?'checked':'')+'" + ">"),
        ("padding:10px 0;border-top", "padding:6px 0;border-top"),
        ("__DATA__", json.dumps(cases, allow_nan=False, separators=(",", ":"))),
    ]
    source = HTML
    for a, b in edits:
        assert source.count(a) == 1, a
        source = source.replace(a, b)
    (DOC / "replay.html").write_text(source, encoding="utf8")
    slim = [
        {**r, "arms": [{k: v for k, v in a.items() if k != "t"} for a in r["arms"]]} for r in cases
    ]
    (DOC / "examples.json").write_text(json.dumps(slim, indent=2) + "\n")


def tracks(cases):
    fig = plt.figure(figsize=(14, 8.4))
    fig.text(
        0.036, 0.93, "Four matched flights, from task track to altitude", size=20, weight="bold"
    )
    fig.text(
        0.036,
        0.884,
        "Colored lines show the three pilots listed in each column. Dashed lines join the turnpoints. A shaded circle marks the finish.",
        color=MUTED,
    )
    for j, case in enumerate(cases):
        left = 0.052 + 0.24 * j
        fig.text(left, 0.82, case["title"], size=13, weight="bold")
        fig.text(left, 0.791, f"{case['day']}   /   seed {case['seed']}", size=9, color=MUTED)
        top = fig.add_axes([left, 0.5, 0.196, 0.26])
        low = fig.add_axes([left, 0.145, 0.196, 0.19])
        route = np.array(case["route"]) / 1000
        top.plot(*route[:, :2].T, ls="--", marker="o", ms=3, mfc="white", c=MUTED, lw=1)
        top.add_patch(Circle(route[-1, :2], route[-1, 2], fc=LIGHT, ec=TEAL, alpha=0.35))
        for i, a in enumerate(a for a in case["arms"] if a["visible"]):
            x, y, h, _, _ = np.array(a["t"]).T
            c = a["c"]
            top.plot(x / 1000, y / 1000, c=c, lw=1.45, alpha=0.91)
            top.scatter(x[-1] / 1000, y[-1] / 1000, c=c, marker="x", s=26, zorder=6)
            low.plot(np.arange(len(h)) / 12, h, c=c, lw=1.3)
            fig.text(
                left,
                0.444 - i * 0.034,
                f"{a['label']}    {a['out'].lower()}   /   {a['end'] / 60:.0f} min",
                c=c,
                size=9.8,
                weight="bold",
            )
        top.set_aspect("equal", "datalim")
        low.axhline(300, color=MUTED, ls=":", lw=1)
        low.set(ylim=(0, None), xlim=(0, None))
        for ax in (top, low):
            style(ax)
    fig.text(
        0.036,
        0.07,
        "Top panels show east and north in km. Crosses mark last samples. Lower panels show altitude in metres against minutes. The dotted line is 300 m.",
        color=MUTED,
    )
    fig.text(
        0.036,
        0.035,
        "All routes are 60 km. Scales vary by case. These examples favor disagreements. The replay includes every pilot for each case.",
        color=MUTED,
    )
    save(fig, "flights")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.titlecolor": INK})
    overview()
    robustness()
    cases = records()
    replay(cases)
    tracks(cases)
    manifest()
