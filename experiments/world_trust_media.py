"""Independent score intervals and standalone trajectory checks for all five pilots."""

import argparse
import json
import os

import numpy as np
import torch
import world_sense as W
from world_media import TITLES, Scene, record, verify_replay
from world_routes import WEATHER
from world_sense_study import PANELS
from world_trust import ALL, ARMS, FIRST, OUT, pilot
from world_trust_report import verify
from world_trust_weather import DOCS

os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl"))
from world_visual_media import GREEN, INK, MUTED, ORANGE, paired_gif, plot_setup  # noqa: E402

DEMO = DOCS / "demo"
PANEL = "mixed16"
NAMES = dict(
    core="Core", predict="Predictive", confidence="Confidence", online="Online", risk="Risk"
)
COLORS = dict(core=MUTED, predict=GREEN, confidence="#3968ca", online="#964995", risk=ORANGE)


def flights(arm, seeds):
    actor, kw = pilot(arm, 4, PANEL, len(seeds))
    return W.fly(actor, seeds, n=len(seeds), split="val", **kw, **PANELS[WEATHER[PANEL]])


def illustrate(case, seed, pair, nominee):
    tracks, manifest, scenes = {}, {}, []
    for arm in ALL:
        score = pair[arm] if arm in pair else flights(arm, [seed])
        actor, kw = pilot(arm, 4, PANEL, 1)
        r = record(actor, seed, fleet_factory=W.Air, split="val", **kw, **PANELS[WEATHER[PANEL]])
        path = DEMO / f"{case}-{arm}.csv"
        score.to_csv(path, index=False, lineterminator="\n")
        manifest[arm] = dict(scored=verify_replay(path, r["result"]), result=r["result"])
        tracks[arm] = r
        if arm in ("predict", nominee):
            scenes.append(Scene(r, NAMES[arm], TITLES[r["result"]["condition"]]))
    paired_gif(scenes, DEMO / f"{case}.gif")
    return manifest, tracks


def profiles(tracks, nominee):
    plt = plot_setup()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9), width_ratios=[1, 1.9])
    for row, case in enumerate(("gain", "loss")):
        geo, alt = axes[row]
        runs = tracks[case]
        r = runs["core"]
        info = r["result"]
        way = np.vstack(([0, 0], r["wp"])) / 1000
        geo.plot(*way.T, "--o", color=INK, markerfacecolor="white", lw=1, ms=6)
        geo.set_aspect("equal", adjustable="datalim")
        geo.set_title(
            f"{info['region'].title()}   /   {info['km']:.0f} km   /   {info['glider']}", pad=12
        )
        geo.set_xlabel("East of launch (km)")
        geo.set_ylabel("North (km)")
        alt.axhline(300, color=MUTED, linestyle=":", lw=1)
        alt.set_title(
            TITLES[info["condition"]]
            + "   /   "
            + NAMES[nominee]
            + (" finishes" if row == 0 else " stops early"),
            pad=12,
        )
        alt.set_ylabel("Height above ground (m)")
        alt.set_xlabel("Elapsed time (min)")
        for arm in [a for a in ALL if a not in ("predict", nominee)] + ["predict", nominee]:
            tr = runs[arm]["track"]
            marker = "o" if runs[arm]["result"]["outcome"] == 1 else "X"
            for ax, x, y in [
                (alt, (tr["t"] - tr["t"][0]) / 60, tr["h"] - tr["gnd"]),
                (geo, tr["x"] / 1000, tr["y"] / 1000),
            ]:
                major = arm in ("predict", nominee)
                ax.plot(
                    x,
                    y,
                    label=NAMES[arm],
                    color=COLORS[arm],
                    lw=1.55 if major else 1.15,
                    alpha=1 if major else 0.75,
                )
                ax.scatter(
                    x[-1],
                    y[-1],
                    marker=marker,
                    color=COLORS[arm],
                    edgecolor="white",
                    s=72,
                    zorder=5,
                )
        alt.set_xlim(left=0)
        alt.set_ylim(bottom=0)
        for ax in (geo, alt):
            ax.grid(color="#e6edf1", lw=0.7)
            ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.082, right=0.98, top=0.82, bottom=0.10, hspace=0.46, wspace=0.26)
    fig.text(0.04, 0.93, "Five pilots, two shared tasks", weight="bold", size=19)
    lines = axes[0, 1].lines[1:]
    by_name = {t.get_label(): t for t in lines}
    fig.legend(
        [by_name[NAMES[a]] for a in ALL],
        [NAMES[a] for a in ALL],
        ncol=5,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.97),
    )
    fig.text(
        0.04,
        0.885,
        "Mixed camera errors   /   1.6× gusts   /   Training seed 4   /   Opposite outcomes selected from a separate demonstration pool",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.022,
        "Dots mark finishes. Crosses mark incomplete flights. The dotted line marks the 300 m reserve. Dashed lines connect the turnpoints.",
        color=MUTED,
    )
    fig.savefig(DEMO / "paths.png", dpi=150)
    plt.close(fig)


def examples():
    torch.set_num_threads(1)
    nominee = verify()
    DEMO.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST["demo"], FIRST["demo"] + 256)
    x, y = [flights(k, seeds) for k in ("predict", nominee)]
    info = dict(panel=PANEL, seed=4, nominee=nominee, pool=[seeds.start, seeds.stop], skipped=[])
    tracks = {}
    for case, gain in (("gain", True), ("loss", False)):
        opposed = x[x.outcome.eq(1).ne(gain) & y.outcome.eq(1).eq(gain)]
        candidates = opposed.assign(gap=(opposed.km - 125).abs()).sort_values(["gap", "seed"])
        for seed in candidates.seed:
            seed = int(seed)
            pair = {k: flights(k, [seed]) for k in ("predict", nominee)}
            if [d.outcome[0] == 1 for d in pair.values()] != [not gain, gain]:
                info["skipped"].append(seed)
                continue
            info[case], tracks[case] = illustrate(case, seed, pair, nominee)
            print(case, seed)
            break
        if case not in info:
            raise RuntimeError("No verified " + case + " case")
    profiles(tracks, nominee)
    (DEMO / "cases.json").write_bytes((json.dumps(info, indent=1) + "\n").encode())


def comparison():
    plt = plot_setup()
    data = json.loads((DOCS / "trust.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 6.3), sharey=True, sharex=True)
    order = [
        (arm, label, section)
        for arm in ARMS
        for label, section in (
            ("Standard", "standard"),
            ("Mixed", "degraded"),
            ("Overall", "primary"),
        )
    ]
    for ax, base in zip(axes, ("core", "predict"), strict=True):
        ax.set_axisbelow(True)
        ax.axvline(0, color="#99acba", lw=1.2)
        ax.grid(axis="x", color="#e1eaf0", lw=0.9)
        for i, (arm, label, section) in enumerate(order):
            color = COLORS[arm]
            y = i + i // 3 * 0.62
            score, lo, hi = data["changes"][arm + "-" + base][section]["score"]
            overall = label == "Overall"
            ax.plot([lo, hi], [y, y], color=color, lw=2.4 if overall else 1.6)
            ax.scatter(
                score,
                y,
                s=46 if overall else 32,
                color=color,
                marker="D" if overall else "o",
                zorder=4,
            )
            ax.text(
                1.03,
                y,
                f"{score:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                weight="bold" if overall else "normal",
            )
        ax.set_title("Compared with " + NAMES[base], pad=12, size=13)
        ax.set_ylim(10.85, -0.7)
        ax.set_yticks(
            [i + i // 3 * 0.62 for i in range(9)], [NAMES[a] + "   /   " + b for a, b, _ in order]
        )
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel("Completion change (percentage points)", labelpad=8)
    fig.subplots_adjust(left=0.195, right=0.923, wspace=0.31, top=0.77, bottom=0.18)
    fig.text(0.045, 0.91, "When does a change of course pay off?", size=19, weight="bold")
    fig.text(
        0.045,
        0.851,
        "Independent weather dates   /   Five training seeds   /   4,096 matched starts per setting   /   Lines show paired 95% intervals",
        color=MUTED,
    )
    fig.text(
        0.045,
        0.041,
        "Both views average normal and 1.6× gusts. Diamonds show the four-setting average. "
        + NAMES[data["nominee"]]
        + " was selected on validation.",
        color=MUTED,
    )
    fig.savefig(DOCS / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("examples", "comparison"))
    args = p.parse_args()
    (examples if args.stage == "examples" else comparison)()
