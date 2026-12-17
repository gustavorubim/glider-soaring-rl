"""Build comparison figures from the committed scorecards alone."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parents[1] / "docs/world/frontier"
INK = "#142e44"
GRAY = "#52677a"
GRID = "#dee7ec"
TEAL = "#00756d"
ORANGE = "#b64b23"
LABELS = dict(
    extra="Extra PPO",
    blind="No lift map",
    prob="Probability map",
    thermal="Thermal reward",
    both="Map + reward",
)
FACTORS = dict(
    width="Thermal width",
    strength="Lift strength",
    drag="Glider drag",
    instruments="Instrument errors",
    latency="Satellite delay",
)
plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": GRAY, "ytick.color": INK})


def load(name):
    return json.loads((DOCS / (name + ".json")).read_text())


def plot(filename, title, subtitle, footnote, columns):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.176, right=0.914, wspace=0.82, top=0.715, bottom=0.21)
    fig.text(0.04, 0.91, title, weight="bold", fontsize=19)
    fig.text(0.04, 0.845, subtitle, color=GRAY, fontsize=11)
    fig.text(0.04, 0.055, footnote, color=GRAY, fontsize=10)
    for ax, (header, values), color in zip(axes, columns, [TEAL, ORANGE], strict=True):
        ax.spines[:].set_visible(False)
        ax.set_title(header, fontsize=13, weight="bold", pad=16, loc="left", color=INK)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_yticks(range(len(values)), [pair[0] for pair in values])
        for i, (_, v) in enumerate(values):
            avg, lo, hi = v
            ax.plot([lo, hi], [i, i], color=color, lw=2)
            ax.scatter([avg], [i], s=76, edgecolor="white", zorder=5, color=color)
            ax.text(
                1.035,
                i,
                f"{avg:+.2f}",
                va="center",
                color=color,
                weight="bold",
                transform=ax.get_yaxis_transform(),
            )
        ax.set_ylim(len(values) - 0.5, -0.5)
        ax.margins(x=0.08)
        ax.set_xlabel("Percentage points", color=GRAY, labelpad=11)
    fig.savefig(DOCS / (filename + ".png"), dpi=128)
    plt.close(fig)


def main():
    val = load("val")["differences"]
    final = load("frontier")
    winner = final["winner"]
    result = final["differences"][winner]
    columns = []
    for p, label in (("normal", "Normal"), ("stress", "Stress")):
        entries = [(title, val[arm][p]["finish"]) for arm, title in LABELS.items()]
        entries.append(("Held out · " + LABELS[winner], result[p]["finish"]))
        columns.append((label, entries))
    plot(
        "training",
        "How training changed task completion",
        "Each point compares a continuation to its own wider-trained parent. Whiskers show 95% paired intervals.",
        "First five rows use 2025 validation weather. The final row uses 2021 weather in six new states. Five seeds, 4,096 tasks per panel.",
        columns,
    )
    rough = load("turbulence")["rough_minus_smooth"]
    columns = []
    for k, title in (("finish", "Task completion"), ("reserve", "Finish with 300 m reserve")):
        entries = [(name, val["single-factor"][key][k]) for key, name in FACTORS.items()]
        entries.append(("Turbulence*", rough["normal"][k]))
        columns.append((title, entries))
    plot(
        "factors",
        "What happens when one condition changes?",
        "Each change is applied separately to the same validation tasks with the wider-trained pilot.",
        "* Turbulence was a follow-up analysis. These effects cannot be added to reconstruct the combined stress panel.",
        columns,
    )
    stats = final["differences"]
    columns = []
    for p, title in (("normal", "Normal"), ("stress", "Stress")):
        labels = [
            "Finish",
            "Reserve finish",
            "Field in range",
            "Field missed",
            "Timeout",
            "Diversion override",
        ]
        data = list(
            zip(
                labels,
                [
                    stats[winner][p][k]
                    for k in ("finish", "reserve", "field", "no_field", "timeout", "override")
                ],
                strict=True,
            )
        )
        columns.append((title, data))
    plot(
        "confirmation",
        "Transfer to six new regions",
        LABELS[winner] + " compared with the wider-trained parent on 2021 forecast days.",
        "Lower is better for field misses and timeouts. The field check is a distance proxy at 200 m above terrain.",
        columns,
    )


if __name__ == "__main__":
    main()
