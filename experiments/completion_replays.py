"""Render scored finishes and drifting thermal fields by the packaged completion pilot for the README."""

import argparse
import csv
import gzip
import json
import subprocess
import tempfile
from dataclasses import dataclass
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
from matplotlib.collections import EllipseCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle, Rectangle
from overnight.audit import AuditedFlight
from overnight.film import record
from overnight.panels import cases

# Select within each condition using only the default pilot's successful flights.
GALLERY = (
    ("core", "dens_0.5", "density-05", "Sparse sky"),
    ("core", "dens_1", "density-1", "Moderate density"),
    ("core", "dens_2", "density-2", "Dense sky"),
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


# The same ground scale in every flight makes density and turn radius comparable.
HALF_WINDOW = 3.0  # km


@dataclass
class SkyFrame:
    center: np.ndarray
    thermals: np.ndarray  # camera-relative x, y, radius (km) and column strength (m/s)
    clouds: np.ndarray
    heading: float
    target: int


def local_positions(x, y, origin, period):
    """Convert field coordinates to km from the ground camera, across periodic seams."""
    delta = np.column_stack((x, y)) - origin
    if period is not None:
        delta -= period * np.rint(delta / period)
    return delta / 1000


class SkyTrace:
    def __init__(self, seconds):
        self.seconds = seconds
        self.steps = None
        self.frames = {}

    def __call__(self, env):
        if self.steps is None:
            self.steps = set(np.linspace(0, round(self.seconds / env.dt), 100, dtype=int))
            self.density = env.thermal_density
        i = env.step_count
        # SB3 resets the environment before returning the terminal transition.
        if i not in self.steps or i in self.frames:
            return
        s, field = env.state, env.thermals
        center = np.round(np.array([s.x, s.y]) / 2000) * 2  # fixed ground camera, 2 km pans
        origin = np.array(env.field_xy(*(1000 * center)))
        bx, by, ex, ey = field.bounds
        period = np.array([ex - bx, ey - by]) if env.thermal_drift else None
        xy = local_positions(field._thermal_x, field._thermal_y, origin, period)
        radius = field._thermal_radius / 1000
        seen = field._thermal_active & (np.max(np.abs(xy), axis=1) <= HALF_WINDOW + radius)
        columns = np.column_stack((xy[seen], radius[seen], field._thermal_strength[seen]))
        cues = local_positions(env.cues.x, env.cues.y, origin, period)
        cues = cues[np.max(np.abs(cues), axis=1) <= HALF_WINDOW + 0.05]
        self.frames[i] = SkyFrame(center, columns, cues, s.heading, env.task.current_waypoint_idx)


def optimize_gif(raw, output):
    # A shared palette lets the encoder reuse unchanged map and chart pixels.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw),
            "-filter_complex",
            "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none",
            "-fps_mode",
            "passthrough",
            "-loop",
            "0",
            "-final_delay",
            "200",
            str(output),
        ],
        check=True,
    )


def render(path, title, track, waypoints, audit, sky):
    teal, grey, green, amber = "#07566c", "#73828a", "#31935f", "#a35c16"
    fig = plt.figure(figsize=(11.2, 6.6), dpi=100, facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.96,
        top=0.83,
        bottom=0.09,
        height_ratios=[3.4, 1],
        hspace=0.42,
        wspace=0.19,
    )
    course, local, altitude = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    )
    unit = "thermal/km²" if sky.density == 1 else "thermals/km²"
    fig.suptitle(
        f"{title}   ·   {audit['km']:.0f} km   ·   {sky.density:.2g} {unit}",
        fontsize=19,
        fontweight="bold",
        y=0.985,
    )
    status = fig.text(0.5, 0.895, "", ha="center", color=teal, fontsize=13)
    xy = track[:, 1:3] / 1000
    wp = np.asarray(waypoints) / 1000
    course.plot(*wp[:, :2].T, "--", color=grey, lw=1.2)
    for i, (x, y, radius) in enumerate(wp[:-1]):
        course.add_patch(Circle((x, y), radius, fill=False, ec=grey, lw=1))
        course.annotate(
            "Start / finish" if i == 0 else f"TP{i}",
            (x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=10,
        )
    bounds = np.vstack([xy, wp[:, :2]])
    midpoint = (bounds.max(0) + bounds.min(0)) / 2
    span = np.ptp(bounds, axis=0).max() / 2 + HALF_WINDOW + 1
    course.set(
        xlim=midpoint[0] + np.array([-span, span]),
        ylim=midpoint[1] + np.array([-span, span]),
        aspect="equal",
        ylabel="North (km)",
        title="Course and flight track",
    )
    viewport = Rectangle(
        (0, 0), HALF_WINDOW * 2, HALF_WINDOW * 2, facecolor="#e4f4f0", edgecolor="#489989", lw=1.4
    )
    course.add_patch(viewport)
    (trail,) = course.plot([], [], color=teal, lw=1.7)
    (glider,) = course.plot([], [], "o", ms=6, color=teal)
    local.set(
        xlim=(-HALF_WINDOW, HALF_WINDOW),
        ylim=(-HALF_WINDOW, HALF_WINDOW),
        xticks=range(-3, 4),
        yticks=range(-3, 4),
        aspect="equal",
        title="Local sky   ·   6 × 6 km, north up",
    )
    columns = EllipseCollection(
        [],
        [],
        [],
        units="xy",
        offsets=np.empty((0, 2)),
        offset_transform=local.transData,
        edgecolors="none",
        zorder=2,
    )
    local.add_collection(columns)
    clouds = local.scatter(
        [], [], s=18, facecolors="none", edgecolors="#798b99", linewidths=0.8, zorder=3
    )
    (recent,) = local.plot([], [], color=teal, lw=1.7, zorder=4)
    (nose,) = local.plot([], [], marker="^", ls="", ms=10, mec="white", mew=0.8, mfc=teal, zorder=5)
    local.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc=green, mec="none", label="Thermal footprint"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#798b99", label="Cloud cue"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    course.set_xlabel("East (km)  ·  box shows local sky")
    elapsed = track[:, 0] / 60
    altitude.set(
        xlim=(0, elapsed[-1]),
        ylim=(0, max(track[:, 3]) * 1.12),
        xlabel="Elapsed flight time (min)",
        ylabel="Height (m AGL)",
    )
    altitude.axhline(300, color=amber, ls=":", lw=1)
    altitude.text(
        0.01,
        300,
        "300 m reserve",
        transform=altitude.get_yaxis_transform(),
        va="bottom",
        fontsize=9,
        color=amber,
    )
    for ax in (course, local, altitude):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.17)
    (height,) = altitude.plot([], [], color=teal, lw=1.9)
    (head,) = altitude.plot([], [], "o", color=teal, ms=4)

    targets = ["start", *(f"TP{j}" for j in range(1, len(wp) - 1)), "finish"]

    def frame(i):
        snap = sky.frames[i]
        trail.set_data(*xy[: i + 1].T)
        glider.set_data([xy[i, 0]], [xy[i, 1]])
        viewport.set_xy(snap.center - HALF_WINDOW)
        th = snap.thermals
        columns.set_offsets(th[:, :2])
        columns.set_widths(2 * th[:, 2])
        columns.set_heights(2 * th[:, 2])
        columns.set_angles(np.zeros(len(th)))
        colors = np.tile(to_rgba(green), (len(th), 1))
        colors[:, 3] = 0.19 + 0.76 * np.clip(th[:, 3] / 4, 0, 1)
        columns.set_facecolors(colors)
        clouds.set_offsets(snap.clouds)
        j = np.searchsorted(track[:, 0], track[i, 0] - 180)
        recent.set_data(*(xy[j : i + 1] - snap.center).T)
        dx, dy = xy[i] - snap.center
        nose.set_data([dx], [dy])
        nose.set_marker(MarkerStyle("^").rotated(deg=-np.degrees(snap.heading)))
        height.set_data(elapsed[: i + 1], track[: i + 1, 3])
        head.set_data([elapsed[i]], [track[i, 3]])
        phase = "Course complete" if i == len(track) - 1 else f"Flying to {targets[snap.target]}"
        status.set_text(
            f"{phase}   ·   {elapsed[i]:.1f} min   ·   {track[i, 3]:.0f} m AGL   ·   "
            f"vario {track[i, 6]:+.1f} m/s   ·   airspeed {track[i, 4]:.1f} m/s"
        )

    steps = sorted(sky.frames)
    if set(steps) != sky.steps or steps[-1] != len(track) - 1:
        raise ValueError("Weather frames do not cover the scored flight")
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            raw = Path(tmp) / "frames.gif"
            encoded = Path(tmp) / "optimized.gif"
            FuncAnimation(fig, frame, frames=steps + [steps[-1]] * 15).save(
                raw, writer=PillowWriter(fps=8)
            )
            optimize_gif(raw, encoded)
            encoded.replace(path)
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
        weather = SkyTrace(float(row["seconds"]))
        track, waypoints, audit = record(
            run,
            AuditedFlight,
            dict(model=model, config=config),
            level,
            sky,
            seed,
            row,
            guidance,
            observe=weather,
        )
        if (
            audit["outcome"] != "finished"
            or audit["points"] != audit["n_points"]
            or audit["seconds"] > audit["limit"]
            or track[-1, 0] != audit["seconds"]
        ):
            raise ValueError(f"Incomplete course replay for seed {seed}")
        dest = args.out / f"{slug}.gif"
        render(dest, title, track, waypoints, audit, weather)
        index.append(
            dict(gif=dest.name, title=title, thermal_density_per_km2=weather.density, flight=row)
        )
        print(f"{dest.name}: finished, seed {seed}", flush=True)
    (args.out / "cases.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
