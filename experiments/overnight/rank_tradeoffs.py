"""Compare completion, shared-finish speed and ground exposure for all ranked policies."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def publish(root: Path, out: Path, image: Path):
    state = json.loads((root / "state.json").read_text())
    ranking = state["rank"]
    if "cap" not in ranking or "warm" not in ranking:
        return
    rows = []
    for name, v in ranking.items():
        paired = v["vs_cap"]
        rows.append(
            dict(
                policy=name,
                episodes=v["n"],
                finished=v["finished"],
                reserve_finishes=v["safe"],
                landouts=v["landouts"],
                timeouts=v["timeouts"],
                low_seconds_per_launch=v["low_s"],
                deadline_cost=v["cost"],
                common_with_capped=paired["common"],
                elapsed_ratio_to_capped=paired["elapsed_ratio"],
                circling_min_delta_to_capped=paired["circle_minutes_delta"],
                capped_only_finishes=paired["losses"],
                candidate_only_finishes=paired["wins"],
                passes_both_development_gates=all(v["gates"]),
            )
        )
    rows.sort(
        key=lambda x: (-x["finished"], -x["reserve_finishes"], x["deadline_cost"], x["policy"])
    )
    with (out / "ranked-policies.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shown = [x for x in rows if x["elapsed_ratio_to_capped"] is not None]
    lead = next((x["policy"] for x in rows if x["passes_both_development_gates"]), None)
    labels = {"cap": "Capped reference", "warm": "Warm start"}
    if lead is not None:
        labels[lead] = "Completion candidate"
    nomination = root / "speed-nomination.json"
    if nomination.is_file():
        nominee = json.loads(nomination.read_text())["candidate"]["name"]
        labels[nominee] = "Speed candidate" if nominee != lead else "Speed and completion candidate"
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")

    def elapsed_change(row):
        return 100 * (row["elapsed_ratio_to_capped"] - 1)

    pts = ax.scatter(
        [elapsed_change(row) for row in shown],
        [row["finished"] for row in shown],
        c=[row["low_seconds_per_launch"] for row in shown],
        cmap="viridis_r",
        s=73,
        edgecolors="white",
        linewidths=0.8,
        alpha=0.9,
    )
    ax.axvline(0, color="#83929a", linewidth=1, linestyle="--", zorder=0)
    ax.axhline(ranking["cap"]["finished"], color="#83929a", linewidth=1, linestyle=":", zorder=0)
    ax.grid(axis="y", alpha=0.13)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(x=0.13, y=0.2)
    offsets = {"cap": (6, -15), "warm": (6, -15)}
    for row in shown:
        name = row["policy"]
        if name in labels:
            ax.annotate(
                labels[name],
                (elapsed_change(row), row["finished"]),
                xytext=offsets.get(name, (5, 8)),
                textcoords="offset points",
                fontsize=9,
                color="#20303c",
                bbox=dict(
                    boxstyle="round,pad=.16", facecolor="white", edgecolor="none", alpha=0.85
                ),
            )
    fig.colorbar(pts, ax=ax, pad=0.025, label="Mean seconds below 300 m per launch")
    ax.set(
        xlabel="Shared-finish elapsed time relative to capped PPO (%)",
        ylabel=f"Completed courses (out of {ranking['cap']['n']})",
        title="Which policies finish more courses and fly faster?",
    )
    ax.set_axisbelow(True)
    fig.suptitle(
        "Development ranking · each time comparison uses its own shared finishes",
        fontsize=10,
        color="#52626c",
    )
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image, dpi=145)
    plt.close(fig)
