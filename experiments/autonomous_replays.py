"""Render scored autonomous flights using only the frozen policy and its recorded history."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from statistics import median

import numpy as np
import pandas as pd
from completion_replays import visible_columns
from full_pilot_bench import GALLERY, PACKAGE, REPORT, digest, simulate, study
from overnight.film import Trace
from PIL import Image, ImageColor, ImageDraw
from roll_replays import dashed, plane, txt

OUT = study.ROOT / "docs/media/autonomous"
INK = "#14334b"
TEAL = "#006d75"
SOFT = "#51697d"
GRID = "#e2ebee"
LIGHT = "#eff5f6"
GOLD = "#ac591d"
GREEN = ["#e0f0df", "#c2e4c5", "#9dd4a8", "#74c48e", "#55aa79"]
W, H = 1000, 624


class Weather:
    """Log geometry and drift for rendering only. Never shared with the network."""

    def __init__(self):
        self.state = []

    def __call__(self, e):
        if e.step_count == 0:
            if self.state:
                return
            t = e.thermals
            self.xy = np.c_[t._thermal_x, t._thermal_y]
            self.radius = t._thermal_radius.copy()
            self.mean = e._mean_strength.copy() * t._thermal_active
            self.phase = e._phase.copy()
            self.freq = e._frequency.copy()
            self.period = np.subtract(t.bounds[2:], t.bounds[:2]) if e.thermal_drift else None
            self.density = e.thermal_density
        self.state.append((*e._drift_off, e.state.heading))

    def columns(self, i, low, high):
        extent = self.radius.max(initial=0.0)
        pos, idx = visible_columns(
            self.xy, self.state[i][:2], self.period, low - extent, high + extent
        )
        # The changing sky renews every 5 seconds at the beginning of the physics step.
        t = 5 * (max(0, i - 1) // 5)
        strength = self.mean[idx] * (1 + 0.75 * np.sin(self.phase[idx] + t * self.freq[idx]))
        active = strength > 0
        return pos[active], self.radius[idx][active], strength[active]


def choose(rows):
    good = rows[rows.outcome == "finished"]
    sample = good if len(good) else rows
    middle = median(sample.seconds)
    return sample.assign(delta=abs(sample.seconds - middle)).sort_values(["delta", "seed"]).iloc[0]


def record(row):
    weather = Weather()

    def observe(env):
        weather.trace = Trace(env, observe=weather)
        return weather.trace

    audit = simulate("autonomous", row.level, row.sky, int(row.seed), observe)
    track, waypoints, _ = weather.trace.completed
    del weather.trace
    for key in ("seconds", "fingerprint", "safe", "outcome", "circle_s", "points", "n_points"):
        if audit[key] != row[key]:
            raise ValueError((key, audit[key], row[key]))
    if (
        not np.isclose(audit["end_alt"], row.end_alt)
        or track[-1, 0] != audit["seconds"]
        or len(track) != len(weather.state)
    ):
        raise ValueError("Trajectory does not match the scorecard")
    return track, np.array(waypoints), audit, weather


def timeline(track, heading):
    """Compress cruise and show one productive circling interval at 1 s per frame."""
    n = len(track) - 1
    broad = np.linspace(0, n, min(211, n + 1), dtype=int)
    length = 48
    if n <= length:
        return broad, None
    yaw = np.unwrap(heading)
    candidates = np.flatnonzero(abs(yaw[length:] - yaw[:-length]) >= math.tau)
    if not len(candidates):
        return broad, None
    gain = track[length:, 3] - track[:-length, 3]
    start = int(candidates[np.argmax(gain[candidates])])
    if gain[start] <= 0:
        return broad, None
    focus = (start, start + length)
    return np.union1d(broad, np.arange(start, start + length + 1)), focus


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{s:02}"


def palette():
    colors = [INK, TEAL, SOFT, GRID, LIGHT, GOLD, "white", "#c6e5e7", "#90a7b4", *GREEN]
    rgb = [ImageColor.getrgb(c) for c in colors]
    for c in rgb[:6]:
        rgb.extend(tuple(round(ch * (1 - p) + 255 * p) for ch in c) for p in (0.2, 0.4, 0.6, 0.8))
    pal = Image.new("P", (1, 1))
    pal.putpalette([v for c in rgb for v in c])
    return pal


class Scene:
    def __init__(self, track, wp, audit, weather, title):
        self.track, self.wp, self.audit, self.weather = track, wp, audit, weather
        self.ticks, self.focus = timeline(track, np.asarray(weather.state)[:, 2])
        self.title = title
        self.xy = track[:, 1:3]
        lo = np.minimum(self.xy.min(0), (wp[:, :2] - wp[:, 2:3]).min(0))
        hi = np.maximum(self.xy.max(0), (wp[:, :2] + wp[:, 2:3]).max(0))
        self.mid = (lo + hi) / 2
        self.scale = float(np.min(np.array([565, 316]) / np.maximum(hi - lo, 1)))
        self.top = 250 * math.ceil(track[:, 3].max() / 250)
        self.graph = np.c_[
            np.linspace(75, 964, len(track)), 574 - 88 * track[:, 3] / self.top
        ].astype(int)
        self.palette = palette()
        self.static = Image.new("RGB", (W, H), LIGHT)
        d = ImageDraw.Draw(self.static)
        d.rectangle((0, 0, W, 72), INK)
        txt(d, 24, 22, "AUTONOMOUS PPO    /    ASK-21", 14, "#c6e5e7", True)
        txt(d, 23, 49, f"{title}   ·   {audit['km']:.1f} km", 24, "white", True)
        txt(d, 24, 94, "FULL COURSE", 15, INK, True)
        txt(d, 656, 94, f"{weather.density:.2g} thermals/km²", 15, SOFT, False, "rm")
        txt(d, 680, 94, "LOCAL VIEW", 15, INK, True)
        txt(d, 975, 94, "1.6 km across", 15, SOFT, False, "rm")
        txt(d, 24, 466, "ALTITUDE   /   m AGL", 15, INK, True)
        txt(d, 970, 466, "Green shows simulated lift columns   ·   North up", 15, SOFT, False, "rm")
        d.rectangle((75, 486, 964, 574), "white")
        for val in (0, self.top // 2, self.top):
            y = 574 - round(88 * val / self.top)
            txt(d, 64, y, val, 13, SOFT, False, "rm")
            d.line((75, y, 964, y), GRID)
        for k in range(5):
            x = 75 + 889 * k / 4
            txt(d, x, 597, clock((len(track) - 1) * k / 4), 14, SOFT, False, "mm")
        y = 574 - 88 * 300 / self.top
        for x in range(75, 960, 10):
            d.line((x, y, x + 5, y), GOLD)

    def map(self, i, local):
        w, h = (296, 224) if local else (634, 334)
        image = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(image)
        scale = w / 1600 if local else self.scale
        center = self.xy[i] if local else self.mid

        def project(points):
            return (points - center) * [scale, -scale] + [w / 2, h / 2]

        # Restrict the field to the padded course rectangle on elongated tasks.
        span = np.array([w, h]) / (2 * scale)
        step = (
            500
            if local
            else 1000 * next((k for k in (1, 2, 5, 10, 20, 50) if k * 1000 * scale > 58), 50)
        )
        for axis in (0, 1):
            start = math.ceil((center[axis] - span[axis]) / step) * step
            for v in np.arange(start, center[axis] + span[axis], step):
                pos = project(np.array([v, v]))[axis]
                d.line((pos, 0, pos, h) if axis == 0 else (0, pos, w, pos), GRID)
        pos, radii, strength = self.weather.columns(i, center - span, center + span)
        pts = project(pos)
        colors = np.clip((strength * 1.05).astype(int), 0, 4)
        for (x, y), r, c in zip(
            pts.tolist(), (radii * scale).tolist(), colors.tolist(), strict=True
        ):
            r = max(0.5, r)
            d.ellipse((round(x - r), round(y - r), round(x + r), round(y + r)), GREEN[c])
        if not local:
            marks = project(self.wp[:, :2])
            for a, b in zip(marks, marks[1:]):
                dashed(d, a, b)
            # Crossing the cylinder edge completes the course, even far from its centre.
            fx, fy = marks[-1]
            r = self.wp[-1, 2] * scale
            d.ellipse((fx - r, fy - r, fx + r, fy + r), outline=GOLD, width=2)
        path = project(self.xy[max(0, i - 100) if local else 0 : i + 1])
        if len(path) > 1:
            d.line(
                list(map(tuple, path.astype(int).tolist())), TEAL, 3 if local else 2, joint="curve"
            )
        if not local:
            for j, (x, y) in enumerate(marks[:-1]):
                d.ellipse((x - 10, y - 10, x + 10, y + 10), INK, "white", 2)
                txt(d, x, y - 1, "S" if j == 0 else str(j), 12, "white", True, "mm")
            bar = step * scale
            d.rectangle((5, h - 33, 20 + bar, h - 4), "white")
            d.line((11, h - 10, 11 + bar, h - 10), INK, 2)
            txt(d, 10, h - 23, f"{step // 1000} km", 12, SOFT)
        x, y = path[-1]
        if local:
            plane(d, x, y, self.weather.state[i][2], TEAL)
        else:
            d.ellipse((x - 6, y - 6, x + 6, y + 6), TEAL, "white", 2)
        return image

    def draw(self, t):
        i = int(t)
        pic = self.static.copy()
        d = ImageDraw.Draw(pic)
        pic.paste(self.map(i, False), (23, 111))
        pic.paste(self.map(i, True), (680, 111))
        _, _, _, alt, speed, bank, vario = self.track[i]
        status = "On task"
        if self.focus and self.focus[0] <= i <= self.focus[1]:
            status = "Climb  ·  slow replay"
        if i == len(self.track) - 1:
            status = {
                "finished": "Finished",
                "landed_out": "Landed out",
                "timeout": "Time expired",
            }[self.audit["outcome"]]
        txt(d, 976, 20, status, 16, "#c6e5e7", True, "rm")
        txt(d, 976, 49, clock(i), 25, "white", True, "rm")
        for k, (name, value) in enumerate(
            [
                ("Altitude", f"{alt:.0f} m"),
                ("Airspeed", f"{speed * 3.6:.0f} km/h"),
                ("Vario", f"{vario:+.1f} m/s"),
                ("Bank", f"{bank:+.0f}°"),
            ]
        ):
            x, y = 683 + 151 * (k % 2), 351 + 54 * (k // 2)
            txt(d, x, y, name, 14, SOFT)
            txt(d, x, y + 22, value, 19, INK, True)
        if i:
            pts = self.graph[: i + 1]
            d.line(list(map(tuple, pts.tolist())), TEAL, 2)
        x, y = self.graph[i]
        d.ellipse((x - 4, y - 4, x + 4, y + 4), TEAL)
        return pic.quantize(palette=self.palette, dither=Image.Dither.NONE)

    def save(self, path):
        frames = (self.draw(t) for t in self.ticks)
        first = next(frames)
        first.save(
            path,
            format="GIF",
            save_all=True,
            append_images=frames,
            loop=0,
            disposal=1,
            duration=[600] + [80] * (len(self.ticks) - 2) + [2100],
            optimize=True,
        )
        with Image.open(path) as img:
            assert img.n_frames == len(self.ticks) and img.size == (W, H)
            img.seek(img.n_frames - 1)
            img.convert("RGB").load()


def render(case):
    slug, title, _, _ = case
    table = pd.read_csv(REPORT / "gallery.csv")
    rows = table[table.condition == slug]
    row = choose(rows)
    track, wp, audit, weather = record(row)
    scene = Scene(track, wp, audit, weather, title)
    target = OUT / f"{slug}.gif"
    scene.save(target)
    print(slug, int(row.seed), row.outcome, target.stat().st_size, flush=True)
    return dict(
        gif=target.name,
        title=title,
        seed=int(row.seed),
        level=row.level,
        sky=row.sky,
        starts=len(rows),
        finishes=int((rows.outcome == "finished").sum()),
        audit=audit,
        density=weather.density,
        frames=len(scene.ticks),
        climb_window=scene.focus,
        sha256=digest(target),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
        cases = list(pool.map(render, GALLERY))
    manifest = dict(
        agent="autonomous",
        model_sha256=digest(PACKAGE / "model.zip"),
        gallery_sha256=digest(REPORT / "gallery.csv"),
        cases=cases,
    )
    (OUT / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
