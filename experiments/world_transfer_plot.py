"""Draw the paired study figures using only the published summaries."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DOCS = Path(__file__).resolve().parents[1] / "docs/world/robustness"
INK, MUTED, GRID = "#152f48", "#50677c", "#dce5eb"
TEAL, ORANGE = "#007871", "#b74a1d"
ARMS = dict(control="More PPO", wide="Wider skies", guided="Teacher", both="Wider + teacher")
SENSOR = dict(ground="Ground reference", margin="Larger margin")
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.titlecolor": INK,
    }
)


def style(ax, title):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=8)
    ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=14)


def card(title, subtitle, note):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.9))
    fig.subplots_adjust(left=0.17, right=0.92, top=0.72, bottom=0.21, wspace=0.60)
    fig.text(0.036, 0.91, title, fontsize=19, weight="bold")
    fig.text(0.036, 0.85, subtitle, color=MUTED)
    fig.text(0.036, 0.045, note, color=MUTED, fontsize=10)
    return fig, axes


def read(split):
    return pd.read_csv(DOCS / f"{split}-scores.csv").set_index(["panel", "name"])


def policies(val, confirm):
    winner = val["winner"]
    fig, axes = card(
        "Which training changes help the pilot finish?",
        "Change from the five original pilots, in percentage points. Whiskers show 95% paired intervals.",
        "4,096 matched tasks per panel and seed. Intervals resample region-days and training seeds. "
        "Only one recipe advanced to 2022.",
    )
    values = list(val["differences"][a] for a in ARMS) + [confirm["differences"][winner]]
    labels = list(ARMS.values()) + [ARMS[winner]]
    for ax, panel, title, color in zip(
        axes, ["normal", "stress"], ["Normal", "Stress"], [TEAL, ORANGE], strict=True
    ):
        style(ax, title)
        ax.axvline(0, color=MUTED, lw=1.1)
        for i, v in enumerate(values):
            y = i if i < 4 else 5.35
            mean, lo, hi = v[panel]["finish"]
            ax.plot([lo, hi], [y, y], "-", color=color, lw=2)
            ax.scatter(mean, y, color=color, s=64, edgecolor="white", zorder=4)
            ax.text(
                1.03,
                y,
                f"{mean:+.2f}",
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
                weight="bold",
                color=color,
            )
        ax.set_yticks([0, 1, 2, 3, 5.35], labels)
        ax.set_ylim(5.95, -0.95)
        for y, caption in [(-0.76, "2025  /  VALIDATION"), (4.57, "2022  /  CONFIRMATION")]:
            ax.text(
                -0.4,
                y,
                caption,
                transform=ax.get_yaxis_transform(),
                color=MUTED,
                va="center",
                fontsize=9,
                weight="bold",
            )
        ax.axhline(4, color=GRID)
        ax.set_xlabel("Finish rate change (points)", labelpad=10)
        ax.margins(x=0.12)
    fig.savefig(DOCS / "training.png", dpi=150)
    plt.close(fig)


def instruments(val):
    d, c = read("val"), read("confirm")
    sensor = val["sensor"]
    fig, axes = card(
        "How altitude error affects field access",
        "Share of all stress flights where the selected field was out of range at the 200 m cutoff. Lower is better.",
        "Same seed 4 pilot throughout. Field access is a distance check in simulation. The ground check assumes 8 m residual noise.",
    )
    forced = [
        ("−40 m", "low40"),
        ("Zero bias", "zero"),
        ("+40 m", "high40"),
        ("+40 m, larger margin", "high40-margin"),
    ]
    original = [
        ("Guard off", "unguarded"),
        ("Standard", ""),
        ("Larger margin", "margin"),
        ("Ground reference", "ground"),
    ]

    def bars(ax, data, entries, start=0):
        for i, (label, key) in enumerate(entries):
            name = "base-4" + ("-" + key if key else "")
            v = data.loc[("stress", name), "no_field"]
            y = i + start
            ax.barh(
                y, v, 0.44, color=TEAL if key in ("margin", "ground", "high40-margin") else ORANGE
            )
            ax.text(v, y, f"  {v:.2f}%", ha="left", va="center", fontsize=10, weight="bold")
            ax.text(-0.03, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center")

    for ax, title in zip(axes, ["Fixed bias · 2025", "Usual instrument errors"], strict=True):
        style(ax, title)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel("Selected field out of range", labelpad=12)
    bars(axes[0], d, forced)
    axes[0].set_ylim(3.7, -0.7)
    bars(axes[1], d, original)
    axes[1].text(0, -0.63, "2025  /  VALIDATION", weight="bold", color=MUTED, fontsize=9)
    if sensor:
        bars(axes[1], c, [("Standard", ""), (SENSOR[sensor], sensor)], 5)
        axes[1].text(0, 4.35, "2022  /  CONFIRMATION", weight="bold", color=MUTED, fontsize=9)
        axes[1].axhline(3.75, color=GRID)
    axes[1].set_ylim(6.6 if sensor else 3.7, -0.95)
    for ax in axes:
        ax.set_xlim(0, np.ceil(1.29 * ax.dataLim.xmax))
    fig.savefig(DOCS / "instruments.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    validation = json.loads((DOCS / "val.json").read_text())
    policies(validation, json.loads((DOCS / "confirm.json").read_text()))
    instruments(validation)
