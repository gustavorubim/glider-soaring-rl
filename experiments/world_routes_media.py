"""Render paired mixed-camera examples and uncertainty intervals from the locked results."""

import argparse
import json
import os

import torch
import world_sense as W
from world_media import TITLES, Scene, record, verify_replay
from world_routes import FIRST, OUT, WEATHER, pilot
from world_routes_weather import DOCS
from world_sense_study import PANELS

os.environ.setdefault("MPLCONFIGDIR", str(OUT / "mpl"))
from world_visual_media import GREEN, INK, MUTED, ORANGE, paired_gif, paths, plot_setup  # noqa: E402

DEMO = DOCS / "demo"
PANEL = "mixed16"
NAMES = dict(core="Core", predict="Predictive", rank="Route PPO")
COLORS = dict(core=MUTED, predict=GREEN, rank=ORANGE)


def flights(arm, seeds):
    actor, kw = pilot(arm, 4, PANEL, len(seeds))
    return W.fly(actor, seeds, n=len(seeds), split="val", **kw, **PANELS[WEATHER[PANEL]])


def illustrate(case, seed, pair):
    tracks, manifest, scenes = {}, {}, []
    for arm, score in zip(NAMES, [flights("core", [seed]), *pair], strict=True):
        actor, kw = pilot(arm, 4, PANEL, 1)
        r = record(actor, seed, fleet_factory=W.Air, split="val", **kw, **PANELS[WEATHER[PANEL]])
        path = DEMO / f"{case}-{arm}.csv"
        score.to_csv(path, index=False, lineterminator="\n")
        manifest[arm] = dict(scored=verify_replay(path, r["result"]), result=r["result"])
        tracks[arm] = r
        if arm != "core":
            scenes.append(Scene(r, NAMES[arm], TITLES[r["result"]["condition"]]))
    paired_gif(scenes, DEMO / f"{case}.gif")
    return manifest, tracks


def examples():
    torch.set_num_threads(1)
    DEMO.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST["demo"], FIRST["demo"] + 256)
    x, y = [flights(k, seeds) for k in ("predict", "rank")]
    info = dict(panel=PANEL, seed=4, pool=[seeds.start, seeds.stop], skipped=[])
    tracks = {}
    for case, gain in (("gain", True), ("loss", False)):
        opposed = x[x.outcome.eq(1).ne(gain) & y.outcome.eq(1).eq(gain)]
        candidates = opposed.assign(gap=(opposed.km - 125).abs()).sort_values(["gap", "seed"])
        for seed in candidates.seed:
            seed = int(seed)
            pair = [flights(k, [seed]) for k in ("predict", "rank")]
            if [d.outcome[0] == 1 for d in pair] != [not gain, gain]:
                info["skipped"].append(seed)
                continue
            info[case], tracks[case] = illustrate(case, seed, pair)
            print(case, seed)
            break
        if case not in info:
            raise RuntimeError("No verified " + case + " case")
    paths(
        tracks,
        names=NAMES,
        colors=COLORS,
        keys=tuple(NAMES),
        output=DEMO / "paths.png",
        subtitle="Mixed sensor errors   /   1.6× gusts   /   Seed 4   /   Separate demonstration starts where the two visual pilots disagree",
    )
    (DEMO / "cases.json").write_bytes((json.dumps(info, indent=1) + "\n").encode())


def comparison():
    plt = plot_setup()
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.0))
    sections = [
        (
            "val",
            "Validation   /   normal gusts",
            [
                ("normal", "Standard"),
                ("sparse", "Half hidden"),
                ("stale", "60 s extra lag"),
                ("false", "Displaced"),
                ("mixed", "Mixed errors"),
            ],
        ),
        (
            "routes",
            "Independent dates",
            [
                ("normal", "Standard"),
                ("rough16", "Standard ×1.6"),
                ("mixed", "Mixed errors"),
                ("mixed16", "Mixed ×1.6"),
                ("false", "Displaced"),
                ("stress", "Mixed stress"),
            ],
        ),
    ]
    for ax, (split, title, pairs) in zip(axes, sections, strict=True):
        data = json.loads((DOCS / f"{split}.json").read_text())["changes"]
        ax.set_axisbelow(True)
        ax.axvline(0, color="#9aabb7", lw=1.25)
        ax.grid(axis="x", color="#e4e9ee", lw=0.8)
        for arm, offset in (("predict", -0.16), ("rank", 0.16)):
            changes = data[arm + "-core"]["panels"]
            for i, (k, _) in enumerate(pairs):
                point, lo, hi = changes[k]["finish"]
                color = COLORS[arm]
                y = i + offset
                ax.plot([lo, hi], [y, y], color=color, lw=2.1)
                ax.scatter(
                    point,
                    y,
                    s=34,
                    marker="o" if arm == "predict" else "D",
                    color=color,
                    label=NAMES[arm] if i == 0 else None,
                    zorder=3,
                )
                ax.text(
                    1.03,
                    y,
                    f"{point:+.2f}",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    weight="bold",
                    va="center",
                )
        ax.set_ylim(len(pairs) - 0.4, -0.65)
        ax.set_yticks(range(len(pairs)), [name for _, name in pairs])
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, fontsize=13, pad=14)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel("Completion change vs Core (percentage points)", labelpad=9)
    fig.subplots_adjust(left=0.124, right=0.927, wspace=0.60, top=0.76, bottom=0.19)
    fig.text(
        0.033, 0.91, "How much can the pilots trust the clouds?", color=INK, size=20, weight="bold"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.964),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.034,
        0.838,
        "Five training seeds   /   4,096 starts per pilot and setting   /   Lines show paired 95% intervals",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.034,
        0.046,
        "Mixed errors combine missed, delayed and displaced detections with outages. Stress includes 2.5× gusts and other simulator changes.",
        color=MUTED,
    )
    fig.savefig(DOCS / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = dict(examples=examples, comparison=comparison)
    parser.add_argument("stage", choices=actions)
    actions[parser.parse_args().stage]()
