"""Matched condition-level completion counts; every cell includes its denominator."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import paired  # noqa: E402


def draw(data, labels, title, out):
    names = list(data)
    for n in names[1:]:
        paired(data[names[0]], data[n])
    conditions = list(dict.fromkeys(r["condition"] for r in data[names[0]]))
    cells = np.zeros((len(conditions), len(names)))
    text = []
    for i, c in enumerate(conditions):
        line = []
        for j, n in enumerate(names):
            rows = [r for r in data[n] if r["condition"] == c]
            k = sum(r["outcome"] == "finished" for r in rows)
            cells[i, j] = k / len(rows)
            line.append(f"{k}/{len(rows)}")
        text.append(line)
    fig, ax = plt.subplots(figsize=(7.6, 2.1 + 0.38 * len(conditions)))
    cmap = LinearSegmentedColormap.from_list(
        "complete", ["#f5f8f9", "#b5d8de", "#377c94", "#174d68"]
    )
    ax.imshow(cells, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(conditions)),
        [c.replace("night:", "").replace("test:", "").replace("@", " / ") for c in conditions],
        fontsize=9,
    )
    ax.tick_params(length=0, pad=7)
    for i, line in enumerate(text):
        for j, label in enumerate(line):
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=10,
                color="white" if cells[i, j] > 0.55 else "#1f3643",
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle(title, fontsize=15, x=0.03, ha="left", y=0.98)
    fig.subplots_adjust(
        left=0.29, right=0.97, bottom=0.06, top=1 - 0.9 / (2.1 + 0.38 * len(conditions))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(a.labels) != len(a.policies):
        p.error("one label per policy")
    data = {}
    for n in a.policies:
        with (a.scores / (n + ".csv")).open() as f:
            data[n] = list(csv.DictReader(f))
    draw(data, a.labels, a.title, a.out)


if __name__ == "__main__":
    main()
