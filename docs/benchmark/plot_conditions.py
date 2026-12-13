"""Plot the historical core and stress conditions from a release scorecard."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = {
    "boss": "Typical realistic sky",
    "dens_2": "2 thermals/km²",
    "dens_1": "1 thermal/km²",
    "dens_0.5": "0.5 thermals/km²",
    "dens_0.25": "0.25 thermals/km²",
    "dens_0.12": "0.12 thermals/km²",
    "width_100m": "100 m thermal radius",
    "width_250m": "250 m thermal radius",
    "width_450m": "450 m thermal radius",
    "wind_0": "Calm",
    "wind_2": "2 m/s surface wind",
    "wind_4": "4 m/s surface wind",
    "wind_6": "6 m/s surface wind",
    "km_50": "50 km course",
    "km_100": "100 km course",
    "km_200": "200 km course",
    "km_300": "300 km course",
}
PROFILES = {
    "completion": ("Eight frames + guidance", "#185a73", "o", -0.18),
    "cruise": ("Clearance-trained + guidance", "#b05128", "s", 0),
    "baseline": ("Four-frame parent + guidance", "#5c666d", "D", 0.18),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing conditions.csv")
    directory = parser.parse_args().directory
    with (directory / "conditions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.7), width_ratios=(1, 1))
    for ax, panel, title in zip(axes, ("core", "stress"), ("Core", "Stress"), strict=True):
        data = {(r["agent"], r["condition"]): r for r in rows if r["panel"] == panel}
        order = [c for c in CONDITIONS if ("completion", c) in data]
        if len(order) != (12 if panel == "core" else 5):
            raise ValueError("incomplete condition panel")
        for agent, (label, color, marker, offset) in PROFILES.items():
            trials = [data[agent, c] for c in order]
            if any(int(t["starts"]) != 30 for t in trials):
                raise ValueError("expected 30 launches per condition")
            ax.scatter(
                [int(t["finishes"]) for t in trials],
                [i + offset for i in range(len(trials))],
                marker=marker,
                color=color,
                s=32,
                label=label,
                clip_on=False,
                zorder=3,
            )
        ax.set(
            yticks=range(len(order)),
            yticklabels=[CONDITIONS[c] for c in order],
            xlim=(-0.5, 30.5),
            xticks=range(0, 31, 5),
            ylim=(len(order) - 0.5, -0.5),
            xlabel="Tasks finished out of 30",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", alpha=0.22)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=2.5)
    fig.savefig(directory / "conditions.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
