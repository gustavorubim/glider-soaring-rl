"""Plots from the paired reports and clock-synchronized flights from separate validation seeds."""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import world_sense as W
from PIL import Image
from world_media import TITLES, H, Scene, record, verify_replay, write
from world_media import W as WIDTH
from world_sense_study import PANELS
from world_thermal import DOCS, FIRST, OUT, pilot

LABELS = dict(
    core="Core",
    extra="Extra PPO",
    geometry="Adaptive geometry",
    exit="Departure",
    student="Student",
    camera="Camera 5 km",
    short="Camera 2.5 km",
    slow="Camera 60 s",
    forecast="Forecast route",
    local="Local oracle",
    lookahead="Route oracle",
)
FOLDER = DOCS / "demo"
INK = "#172d43"
TEAL = "#007769"
RUST = "#ba4c28"
GREY = "#536678"


def run_demo(arm, seeds):
    actor, kw = pilot(arm, 4)
    return W.fly(actor, seeds, n=len(seeds), split="val", **kw, **PANELS["rough16"])


def illustrate(case, arm, seed, scored):
    scenes, manifest = [], {}
    for label, frame in zip(("core", arm), scored, strict=True):
        actor, kw = pilot(label, 4)
        info = record(actor, seed, fleet_factory=W.Air, split="val", **kw, **PANELS["rough16"])
        path = FOLDER / f"{case}-{label}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        receipt = verify_replay(path, info["result"])
        manifest[label] = dict(scored=receipt, result=info["result"])
        scenes.append(Scene(info, LABELS[label], TITLES[info["result"]["condition"]]))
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
    write(frames, FOLDER / f"{case}.gif", [850] + [105] * 118 + [2400])
    return manifest


def examples():
    torch.set_num_threads(1)
    FOLDER.mkdir(parents=True, exist_ok=True)
    arm = json.loads((DOCS / "val.json").read_text())["finalist"]
    seeds = range(FIRST["demo"], FIRST["demo"] + 256)
    x, y = [run_demo(k, seeds) for k in ("core", arm)]
    info = dict(arm=arm, panel="rough16", seed=4, pool=[seeds.start, seeds.stop], skipped=[])
    for case, gain in (("gain", True), ("loss", False)):
        mask = (x.outcome.eq(1) != gain) & (y.outcome.eq(1) == gain)
        candidates = x[mask].copy()
        candidates["gap"] = (candidates.km - 125).abs()
        for seed in candidates.sort_values("gap").seed:
            seed = int(seed)
            pair = [run_demo(k, [seed]) for k in ("core", arm)]
            if [d.outcome[0] == 1 for d in pair] != [not gain, gain]:
                info["skipped"].append(seed)
                continue
            info[case] = illustrate(case, arm, seed, pair)
            break
        if case not in info:
            raise RuntimeError("No verified " + case + " case")
    (FOLDER / "cases.json").write_text(json.dumps(info, indent=1) + "\n")


def plot():
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = json.loads((DOCS / "val.json").read_text())
    result = json.loads((DOCS / "thermal.json").read_text())
    best = LABELS[v["finalist"]]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.9))
    keys = ["geometry", "exit", "student", "extra", "short", "camera", "slow", "forecast"]
    for j, (title, metric) in enumerate(
        [
            ("Completion  ·  points", "finish"),
            ("XC speed  ·  km/h", "speed"),
            ("Circling  ·  minutes", "circle"),
        ]
    ):
        ax = axs[j]
        ax.axvline(0, color="#98a8b9", lw=1.25)
        for i, k in enumerate(keys):
            z = v["changes"][k]
            point, lo, hi = z["score"] if not j else z["panels"]["normal"][metric]
            color = GREY if lo <= 0 <= hi else (TEAL if (point > 0) != (j == 2) else RUST)
            ax.plot([lo, hi], [i, i], color=color, lw=2.2)
            ax.scatter(
                point,
                i,
                s=59 if k == v["finalist"] else 32,
                marker="D" if k == v["finalist"] else "o",
                color=color,
                zorder=2,
            )
            ax.text(
                1.025,
                i,
                f"{point:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=10,
                color=color,
            )
        ax.grid(axis="x", color="#ecf0f3")
        ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys] if j == 0 else [""] * len(keys))
        ax.tick_params(length=0, pad=10)
        ax.set_ylim(len(keys) - 0.4, -0.6)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
    fig.subplots_adjust(left=0.17, right=0.925, bottom=0.19, top=0.76, wspace=0.43)
    fig.text(0.035, 0.91, "Which changes helped Core?", size=21, weight="bold")
    fig.text(
        0.035,
        0.846,
        "Validation   /   Five pilots per approach   /   4,096 matched starts per pilot and setting   /   Lines show 95% intervals",
        color=GREY,
    )
    fig.text(
        0.035,
        0.063,
        "Completion averages normal and 1.6× turbulence. Speed and circling use common normal finishes. Diamonds mark the finalist.",
        fontsize=10,
        color=GREY,
    )
    fig.savefig(DOCS / "comparison.png", dpi=155)
    plt.close(fig)
    data = (
        pd.read_csv(DOCS / "thermal-scores.csv").groupby(["panel", "arm"]).mean(numeric_only=True)
    )
    panels = ["normal", "rough16", "stress", "les"]
    names = ["Normal", "1.6× turbulence", "Stress", "Large-eddy"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in zip(
        axs, ("finish", "reserve"), ("Task completed", "Completed with 300 m reserve"), strict=True
    ):
        for j, k in enumerate(("core", v["finalist"])):
            scores = [data.loc[(p, k), key] for p in panels]
            pos = np.arange(4) + (-0.17 if not j else 0.17)
            bars = ax.barh(pos, scores, height=0.295, color=TEAL if j else "#8294a8")
            ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10)
        ax.set_xlim(0, 103)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks(range(4), names if ax == axs[0] else [""] * 4)
        ax.tick_params(length=0, pad=8)
        ax.set_xticks([])
        ax.set_title(title, loc="left", fontsize=13, weight="bold")
    fig.subplots_adjust(left=0.16, top=0.72, bottom=0.09, wspace=0.10, right=0.98)
    fig.text(0.035, 0.89, "Independent weather test", fontsize=20, weight="bold")
    fig.text(0.035, 0.803, "■  Core", color=GREY, weight="bold")
    fig.text(0.135, 0.803, "■  " + best, color=TEAL, weight="bold")
    fig.text(
        0.42,
        0.803,
        "Five training seeds   /   Six regions   /   4,096 starts per panel",
        color=GREY,
    )
    delta = result["against_core"]["score"]
    fig.text(
        0.035,
        0.04,
        f"Main completion change   {delta[0]:+.2f} points   (95% interval {delta[1]:+.2f} to {delta[2]:+.2f}).   The large-eddy panel reuses validation flows.",
        color=GREY,
        fontsize=10,
    )
    fig.savefig(DOCS / "confirmation.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plot", "examples"])
    {"plot": plot, "examples": examples}[parser.parse_args().stage]()
