"""Render six scored finishes by the packaged completion pilot for the README."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np
import torch
from benchmark import file_hash
from profiles import profile

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
from overnight.audit import AuditedFlight
from overnight.film import record
from overnight.panels import cases

# Select within each condition using only the default pilot's successful flights.
GALLERY = (
    ("core", "boss", "realistic-sky", "Realistic sky"),
    ("core", "km_200", "long-course", "Long out-and-return"),
    ("core", "wind_4", "wind", "4 m/s surface wind"),
    ("general", "night:many@shifted", "turnpoints", "Multi-turnpoint course"),
    ("streets", "night:ordinary@streets", "thermal-streets", "Thermal streets"),
    ("soundings", "night:ordinary@sonde_test", "measured-wind", "Measured Tampa winds"),
)


def typical_finish(rows, panel, condition):
    finishes = [
        row
        for row in rows
        if row["agent"] == "completion"
        and row["panel"] == panel
        and row["condition"] == condition
        and row["response"] == "standard"
        and row["outcome"] == "finished"
    ]
    if not finishes:
        raise ValueError(f"No completion pilot finishes in {panel}/{condition}")
    mid = median(float(r["seconds"]) for r in finishes)
    return min(finishes, key=lambda r: (abs(float(r["seconds"]) - mid), int(r["seed"])))


def render(path, title, track, waypoints, audit):
    teal, grey = "#14677a", "#647683"
    fig, (course, altitude) = plt.subplots(
        2,
        1,
        figsize=(6.5, 5.1),
        dpi=100,
        gridspec_kw={"height_ratios": (3, 1)},
    )
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.13, right=0.96, hspace=0.48)
    fig.suptitle(f"{title}  ·  {audit['km']:.0f} km", fontsize=15, fontweight="bold", y=0.98)
    status = fig.text(0.5, 0.90, "", ha="center", color=teal, fontsize=11)
    xy = track[:, 1:3] / 1000
    wp = np.asarray(waypoints) / 1000
    course.plot(*wp[:, :2].T, "--", color=grey, lw=1.1)
    for i, (x, y, radius) in enumerate(wp[:-1]):
        course.add_patch(Circle((x, y), radius, fill=False, color=grey, lw=1))
        course.annotate(
            "Start / finish" if i == 0 else f"TP{i}",
            (x, y),
            xytext=(3, 4),
            textcoords="offset points",
            fontsize=9,
        )
    course.update_datalim(xy)
    course.autoscale_view()
    course.margins(x=0.16, y=0.16)
    course.set(aspect="equal", xlabel="East (km)", ylabel="North (km)")
    elapsed = track[:, 0] / 60
    altitude.set(
        xlim=(0, elapsed[-1]),
        ylim=(0, max(track[:, 3]) * 1.12),
        xlabel="Elapsed flight time (min)",
        ylabel="Height (m AGL)",
    )
    altitude.axhline(300, color="#92621c", ls=":", lw=1)
    altitude.text(
        0.01,
        300,
        "300 m reserve",
        transform=altitude.get_yaxis_transform(),
        va="bottom",
        fontsize=8,
        color="#835615",
    )
    for ax in (course, altitude):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.13)
    (trail,) = course.plot([], [], color=teal, lw=1.8)
    (glider,) = course.plot([], [], "o", ms=6, color=teal)
    (height,) = altitude.plot([], [], color=teal, lw=1.6)

    def frame(i):
        trail.set_data(*xy[: i + 1].T)
        glider.set_data([xy[i, 0]], [xy[i, 1]])
        height.set_data(elapsed[: i + 1], track[: i + 1, 3])
        if i == len(track) - 1:
            status.set_text(
                f"Course complete  ·  {elapsed[i]:.1f} min  ·  {track[i, 3]:.0f} m at finish"
            )
        else:
            status.set_text(
                f"{elapsed[i]:.1f} min  ·  {track[i, 3]:.0f} m AGL  ·  {track[i, 4]:.1f} m/s airspeed"
            )

    frames = list(np.linspace(0, len(track) - 1, 80, dtype=int)) + [len(track) - 1] * 15
    try:
        FuncAnimation(fig, frame, frames=frames).save(path, writer=PillowWriter(fps=8))
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, config, guidance = profile("completion")
    manifest = json.loads((args.scores / "manifest.json").read_text())
    if manifest["inputs"]["agents"]["completion"] != dict(
        model_sha256=file_hash(model), config_sha256=file_hash(config), guidance=guidance
    ):
        raise ValueError("The completion profile differs from the scored profile")
    with gzip.open(args.scores / "flights.csv.gz", "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    torch.set_num_threads(1)
    for panel, condition, slug, title in GALLERY:
        row = typical_finish(rows, panel, condition)
        seed = int(row["seed"])
        level, sky = next(
            (level, sky) for label, level, sky, s in cases(panel) if (label, s) == (condition, seed)
        )
        track, waypoints, audit = record(
            run, AuditedFlight, dict(model=model, config=config), level, sky, seed, row, guidance
        )
        if (
            audit["outcome"] != "finished"
            or audit["points"] != audit["n_points"]
            or audit["seconds"] > audit["limit"]
            or track[-1, 0] != audit["seconds"]
        ):
            raise ValueError(f"Incomplete course replay for seed {seed}")
        dest = args.out / f"{slug}.gif"
        render(dest, title, track, waypoints, audit)
        index.append(dict(gif=dest.name, title=title, flight=row))
        print(f"{dest.name}: finished, seed {seed}", flush=True)
    (args.out / "cases.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
