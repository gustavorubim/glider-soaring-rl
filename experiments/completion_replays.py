"""Render scored finishes and drifting thermal fields by the packaged completion pilot for the README."""

import argparse
import csv
import gzip
import json
import subprocess
import tempfile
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
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Circle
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


class SkyTrace:
    """Keep the launch layout and sample the wind displacement on the episode clock."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.frames = {}

    def __call__(self, env):
        i = env.step_count
        if i == 0:
            if self.frames:  # SB3 automatically resets after the scored finish.
                return
            field = env.thermals
            self.density = env.thermal_density
            self.xy = np.column_stack((field._thermal_x, field._thermal_y)) / 1000
            self.radius = field._thermal_radius.copy() / 1000
            lo_x, lo_y, hi_x, hi_y = field.bounds
            self.period = np.array([hi_x - lo_x, hi_y - lo_y]) / 1000 if env.thermal_drift else None
            self.initial_strength = field._thermal_strength.copy()
            self.initial_strength[~field._thermal_active] = 0
            # Keep a drifting column identifiable between adjacent frames, even in strong wind.
            winds = [np.hypot(*env.wind.get_wind_at_altitude(z)) for z in np.linspace(0, 3300, 34)]
            drift_interval = (
                0.7 * np.median(field._thermal_radius) / max(max(winds), 0.01)
                if len(field._thermal_radius)
                else np.inf
            )
            self.stride = max(1, int(min(self.seconds / 320, 30, drift_interval) / env.dt))
            self.last_step = round(self.seconds / env.dt)
        if i % self.stride and i != self.last_step:
            return
        strength = self.initial_strength
        if env.changing_sky:
            strength = env.thermals._thermal_strength.copy()
            strength[~env.thermals._thermal_active] = 0
        self.frames[i] = (env._drift_off.copy() / 1000, strength)


def visible_columns(xy, drift, period, low, high):
    """Return ground-frame centres and their source indices, including periodic copies."""
    points = xy + drift
    if period is None:
        keep = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
        return points[keep], keep
    base = low + np.remainder(points - low, period)
    offsets, indices = [], []
    for tile in np.ndindex(*np.ceil((high - low) / period).astype(int)):
        copy = base + period * tile
        keep = np.flatnonzero(np.all(copy <= high, axis=1))
        offsets.append(copy[keep])
        indices.append(keep)
    return np.concatenate(offsets), np.concatenate(indices)


def encode_gif(video, path):
    """Use a single palette throughout so stationary map features keep the same colours."""
    palette = video.with_suffix(".png")
    ffmpeg = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    subprocess.run(
        [*ffmpeg, "-vf", "palettegen=max_colors=16", "-frames:v", "1", str(palette)], check=True
    )
    subprocess.run(
        [
            *ffmpeg,
            "-i",
            str(palette),
            "-lavfi",
            "paletteuse=dither=none",
            "-loop",
            "0",
            "-final_delay",
            "200",
            str(path),
        ],
        check=True,
    )


def render(path, title, track, waypoints, audit, sky):
    xy, wp = track[:, 1:3] / 1000, np.asarray(waypoints) / 1000
    # Include every cylinder and the full flown track, even on a wide diversion.
    low = np.minimum(xy.min(0), (wp[:, :2] - wp[:, 2:3]).min(0))
    high = np.maximum(xy.max(0), (wp[:, :2] + wp[:, 2:3]).max(0))
    pad = max(1.0, 0.04 * max(high - low))
    low, high = low - pad, high + pad
    # A long north-south course fits a landscape page with north to the right.
    # This is one rigid orientation for the entire flight, including the wind and all tracks.
    north_right = high[1] - low[1] > high[0] - low[0]

    def project(points):
        return np.column_stack((points[:, 1], -points[:, 0])) if north_right else points

    corners = project(np.stack((low, high)))
    view_lo, view_hi = corners.min(0), corners.max(0)
    course_xy, way_xy = project(xy), project(wp[:, :2])

    teal, grey = "#074e66", "#657580"
    fig = plt.figure(figsize=(11.2, 6.6), dpi=100, facecolor="white")
    grid = fig.add_gridspec(
        2, 1, left=0.09, right=0.965, top=0.88, bottom=0.08, height_ratios=(5, 1), hspace=0.42
    )
    course, altitude = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    unit = "thermal/km²" if sky.density == 1 else "thermals/km²"
    fig.suptitle(
        f"{title}   ·   {audit['km']:.0f} km   ·   {sky.density:.2g} {unit}",
        y=0.986,
        fontsize=19,
        fontweight="bold",
    )
    status = fig.text(0.5, 0.925, "", ha="center", color=teal, fontsize=12)
    course.set(
        xlim=(view_lo[0], view_hi[0]),
        ylim=(view_lo[1], view_hi[1]),
        aspect="equal",
        xlabel="North (km)" if north_right else "East (km)",
        ylabel="West (km)" if north_right else "North (km)",
    )
    course.set_autoscale_on(False)
    columns = EllipseCollection(
        [],
        [],
        [],
        units="xy",
        offsets=np.empty((0, 2)),
        offset_transform=course.transData,
        edgecolors="none",
        zorder=1,
    )
    course.add_collection(columns)
    course.plot(*way_xy.T, "--", color=grey, lw=1.25, zorder=2)
    for j, ((x, y), radius) in enumerate(zip(way_xy[:-1], wp[:-1, 2], strict=True)):
        course.add_patch(Circle((x, y), radius, fill=False, ec=grey, lw=1.1, zorder=3))
        course.annotate(
            "Start / finish" if j == 0 else f"TP{j}",
            (x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=10,
            zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.7),
        )
    (trail,) = course.plot([], [], color=teal, lw=1.9, zorder=4)
    (nose,) = course.plot([], [], "o", color=teal, mec="white", mew=1, ms=8, zorder=5)
    elapsed = track[:, 0] / 60
    altitude.set(
        xlim=(0, elapsed[-1]),
        ylim=(0, track[:, 3].max() * 1.1),
        xlabel="Elapsed flight time (min)",
        ylabel="Height (m AGL)",
    )
    altitude.axhline(300, color="#a35c16", ls=":", lw=1)
    altitude.text(
        0.005,
        300,
        "300 m reserve",
        transform=altitude.get_yaxis_transform(),
        va="bottom",
        size=9,
        color="#835615",
    )
    (height,) = altitude.plot([], [], color=teal, lw=1.7)
    for ax in (course, altitude):
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.12)
    fig.text(
        0.965,
        0.013,
        "Green discs = thermal columns   ·   darker = stronger",
        ha="right",
        color="#387754",
        size=10,
    )
    # Extend centre selection by the largest radius so columns enter at the map edge.
    margin = sky.radius.max(initial=0.0)
    if max(sky.frames) != len(track) - 1:
        raise ValueError("Weather samples do not reach the scored finish")
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            video = Path(tmp) / "flight.mkv"
            writer = FFMpegWriter(fps=20, codec="ffv1", extra_args=["-threads", "1"])
            with writer.saving(fig, str(video), 100):
                for i, (drift, strength) in sky.frames.items():
                    centers, ids = visible_columns(
                        sky.xy, drift, sky.period, low - margin, high + margin
                    )
                    active = strength[ids] > 0
                    centers, ids = centers[active], ids[active]
                    columns.set_offsets(project(centers))
                    columns.set_widths(2 * sky.radius[ids])
                    columns.set_heights(2 * sky.radius[ids])
                    columns.set_angles(np.zeros(len(ids)))
                    # Opaque pastel colours preserve the readable low-contrast field
                    # of the original circuit GIFs without dithering or flickering palettes.
                    alpha = np.clip(0.14 + 0.09 * strength[ids], 0, 0.58)
                    colors = 1 - alpha[:, None] * (1 - np.array([0.12, 0.54, 0.27]))
                    columns.set_facecolors(colors)
                    trail.set_data(*course_xy[: i + 1].T)
                    nose.set_data([course_xy[i, 0]], [course_xy[i, 1]])
                    height.set_data(elapsed[: i + 1], track[: i + 1, 3])
                    progress = "Course complete" if i == len(track) - 1 else "On course"
                    status.set_text(
                        f"{progress}   ·   {elapsed[i]:.1f} min   ·   {track[i, 3]:.0f} m AGL"
                    )
                    writer.grab_frame()
            output = Path(tmp) / "gallery.gif"
            encode_gif(video, output)
            output.replace(path)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--only",
        choices=[g[2] for g in GALLERY],
        help="render one GIF without replacing the gallery index",
    )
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
        if args.only and slug != args.only:
            continue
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
    if not args.only:
        (args.out / "cases.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
