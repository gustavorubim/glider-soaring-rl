"""Paired flight replays, route profiles, instrument and performance comparisons."""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import world_sense as W
import world_thermal as T
from PIL import Image
from world_media import TITLES, H, Scene, record, verify_replay, write
from world_media import W as WIDTH
from world_sense_study import PANELS
from world_visual import FIRST, OUT, pilot
from world_visual_weather import DOCS

os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
INK, MUTED, GREEN, BLUE, ORANGE = "#142c42", "#506780", "#047867", "#275b9a", "#bb5421"
COLORS = dict(core=MUTED, predict=GREEN, direct=ORANGE, camera=BLUE, control="#8a658e")
NAMES = dict(
    core="Core",
    predict="Lift forecast",
    direct="Visual PPO",
    camera="Fixed camera",
    control="Masked PPO",
)
DEMO = DOCS / "demo"


def plot_setup():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#cfdae3",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )
    return plt


def read(name):
    return json.loads((DOCS / (name + ".json")).read_text())


def flights(arm, seeds):
    actor, kw = pilot(arm, 4)
    return W.fly(actor, seeds, n=len(seeds), split="val", **kw, **PANELS["rough16"])


def illustrate(case, arm, seed, pair):
    scenes, manifest, tracks = [], {}, {}
    other = "direct" if arm == "predict" else "predict"
    for key, frame in zip(("core", arm, other), [*pair, flights(other, [seed])], strict=True):
        actor, kw = pilot(key, 4)
        r = record(actor, seed, fleet_factory=W.Air, split="val", **kw, **PANELS["rough16"])
        path = DEMO / f"{case}-{key}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        receipt = verify_replay(path, r["result"])
        manifest[key] = dict(scored=receipt, result=r["result"])
        tracks[key] = r
        if key != other:
            scenes.append(Scene(r, NAMES[key], TITLES[r["result"]["condition"]]))
    paired_gif(scenes, DEMO / f"{case}.gif")
    return manifest, tracks


def paired_gif(scenes, output):
    """Keep both views on one clock and hold a completed flight at its final frame."""
    ticks = np.linspace(0, max(sc.n for sc in scenes) - 1, 120, dtype=int)
    for scene in scenes:
        scene.focus = None
        scene.ticks = np.minimum(ticks, scene.n - 1)
    frames = []
    for i in range(len(ticks)):
        canvas = Image.new("P", (WIDTH * 2, H))
        canvas.putpalette(scenes[0].palette.getpalette())
        for j, scene in enumerate(scenes):
            canvas.paste(scene.draw(i), (j * WIDTH, 0))
        frames.append(canvas)
    write(frames, output, [850] + [105] * 118 + [2400])


def paths(
    tracks,
    *,
    names=NAMES,
    colors=COLORS,
    keys=("core", "direct", "predict"),
    output=DEMO / "paths.png",
    subtitle=None,
):
    plt = plot_setup()
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), width_ratios=[1, 1.6])
    for row, case in enumerate(("gain", "loss")):
        geo, alt = axes[row]
        info = tracks[case]["core"]["result"]
        wp = np.vstack(([0, 0], tracks[case]["core"]["wp"])) / 1000
        geo.plot(*wp.T, "--o", lw=1.3, markerfacecolor="white", ms=6, color=INK, zorder=1)
        geo.set_aspect("equal", adjustable="datalim")
        geo.set_title(
            f"{info['region'].title()}   /   {info['km']:.0f} km   /   {info['glider']}", pad=10
        )
        geo.set_xlabel("East of launch (km)")
        geo.set_ylabel("North (km)")
        alt.set_title(TITLES[info["condition"]] + "   /   height above ground", pad=10)
        alt.axhline(300, color=INK, linestyle=":", lw=1)
        alt.set_xlabel("Elapsed time (min)")
        alt.set_ylabel("Height (m)")
        for key in keys:
            r = tracks[case][key]
            t = r["track"]
            c = colors[key]
            xy = np.column_stack((t["x"], t["y"])) / 1000
            mins = (t["t"] - t["t"][0]) / 60
            height = t["h"] - t["gnd"]
            geo.plot(*xy.T, color=c, lw=1.35, alpha=0.88)
            alt.plot(mins, height, color=c, lw=1.2, alpha=0.9, label=names[key])
            marker = "o" if r["result"]["outcome"] == 1 else "X"
            geo.scatter(*xy[-1], color=c, marker=marker, s=64, edgecolor="white", zorder=3)
            alt.scatter(
                mins[-1], height[-1], color=c, marker=marker, s=64, edgecolor="white", zorder=3
            )
        alt.set_ylim(bottom=0)
        alt.set_xlim(left=0)
        for ax in (geo, alt):
            ax.grid(color="#e6edf1", lw=0.7)
            ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.105, wspace=0.25, hspace=0.46)
    fig.text(0.035, 0.93, "Three pilots on the same two tasks", fontsize=20, weight="bold")
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.97),
    )
    fig.text(
        0.035,
        0.885,
        subtitle
        or "Separate demonstration starts   /   Core seed 4   /   1.6× gusts   /   One win and one loss for the selected challenger",
        color=MUTED,
    )
    fig.text(
        0.035,
        0.024,
        "Circles mark finishes. Crosses mark incomplete tasks. The dotted line marks 300 m. The dashed line connects the turnpoints.",
        color=MUTED,
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)


def examples():
    torch.set_num_threads(1)
    DEMO.mkdir(parents=True, exist_ok=True)
    arm = read("val")["finalist"]
    seeds = range(FIRST["demo"], FIRST["demo"] + 256)
    x, y = [flights(k, seeds) for k in ("core", arm)]
    info = dict(arm=arm, panel="rough16", seed=4, pool=[seeds.start, seeds.stop], skipped=[])
    tracks = {}
    for case, gain in (("gain", True), ("loss", False)):
        mask = (x.outcome.eq(1) != gain) & (y.outcome.eq(1) == gain)
        candidates = x[mask].copy()
        candidates["gap"] = (candidates.km - 125).abs()
        for seed in candidates.sort_values("gap").seed:
            seed = int(seed)
            pair = [flights(k, [seed]) for k in ("core", arm)]
            if [d.outcome[0] == 1 for d in pair] != [not gain, gain]:
                info["skipped"].append(seed)
                continue
            info[case], tracks[case] = illustrate(case, arm, seed, pair)
            print(case, seed)
            break
        if case not in info:
            raise RuntimeError("No verified " + case + " case")
    paths(tracks)
    (DEMO / "cases.json").write_text(json.dumps(info, indent=1) + "\n")


def instrument():
    plt = plot_setup()
    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    old = json.loads((T.DOCS / "probe.json").read_text())["1"]
    new = read("physics")["probe"]["1"]
    for data, color, label in ((old, ORANGE, "Previous"), (new, GREEN, "Corrected")):
        ax.plot(range(9), [*data.values(), data["0"]], "o-", color=color, label=label, lw=2, ms=5)
    ax.set_xticks(range(9), "N NE E SE S SW W NW N".split())
    ax.set_ylim(-0.06, 0.9)
    ax.set_ylabel("Change in reading (m/s)")
    ax.grid(axis="y", color="#e1eaf1")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.subplots_adjust(top=0.73, left=0.12, right=0.96, bottom=0.21)
    fig.text(0.05, 0.88, "The same headwind step on eight headings", weight="bold", size=17)
    fig.text(
        0.05,
        0.79,
        "First variometer sample after a 1 m/s headwind change at 30 m/s, with one-second lag",
        color=MUTED,
    )
    fig.savefig(DOCS / "instrument.png", dpi=150)
    plt.close(fig)


def compare():
    plt = plot_setup()
    val, result = read("val"), read("visual")
    arm = result["finalist"]
    data = pd.read_csv(DOCS / "visual-scores.csv").groupby(["panel", "arm"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    rows = [(NAMES[k], val["changes"][k]["core"]["score"]) for k in ("predict", "direct")]
    rows += [(NAMES[k], val["controls"][k]["score"]) for k in ("camera", "control")]
    rows += [("vs " + NAMES[k], change["score"]) for k, change in result["changes"].items()]
    ax, b = axes
    ax.axvline(0, color="#abc0d2", lw=1.2)
    for i, (label, (point, low, high)) in enumerate(rows):
        y = i + int(i >= 4)
        color = GREEN if low > 0 else (ORANGE if high < 0 else MUTED)
        ax.plot([low, high], [y, y], color=color, lw=2)
        ax.scatter([point], [y], color=color, s=38, zorder=2)
        ax.text(
            1.025,
            y,
            f"{point:+.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold",
        )
    ax.set_yticks([i + int(i >= 4) for i in range(len(rows))], [r[0] for r in rows])
    ax.set_ylim(len(rows) + 0.6, -0.75)
    ax.text(
        0,
        4.1,
        "Independent test    /    " + NAMES[arm],
        transform=ax.get_yaxis_transform(),
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        weight="bold",
    )
    ax.set_title("Validation    /    change from Core", pad=12)
    ax.set_xlabel("Completion change (percentage points)")
    ax.grid(axis="x", color="#e6edf1")
    panels = ["normal", "rough16", "stress", "les"]
    for i, key in enumerate(["core", arm]):
        rects = b.barh(
            np.arange(4) + 0.17 * (2 * i - 1),
            [data.loc[(p, key), "finish"] for p in panels],
            height=0.30,
            color=COLORS[key],
            label=NAMES[key],
        )
        b.bar_label(rects, fmt="%.2f%%", padding=4, color=INK)
    b.set_yticks(range(4), ["Normal", "1.6× gusts", "Stress", "Large-eddy"])
    b.set_ylim(3.6, -0.6)
    b.set_xlim(0, 102)
    b.set_xticks([])
    b.spines["bottom"].set_visible(False)
    b.set_title("Independent test    /    task completion", pad=12)
    b.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.19))
    fig.subplots_adjust(left=0.136, right=0.985, top=0.738, bottom=0.18, wspace=0.54)
    fig.text(0.035, 0.90, "Can Core make better use of clouds?", weight="bold", fontsize=20)
    fig.text(
        0.035,
        0.825,
        "Five training seeds    /    4,096 starts per pilot and setting    /    Lines show paired 95% intervals",
        color=MUTED,
    )
    fig.text(
        0.035,
        0.032,
        "The main score averages normal and 1.6× gusts. Large-eddy flows are reused and have no optical scene.",
        color=MUTED,
    )
    fig.savefig(DOCS / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    actions = dict(instrument=instrument, examples=examples, compare=compare)
    p.add_argument("stage", choices=actions)
    actions[p.parse_args().stage]()
