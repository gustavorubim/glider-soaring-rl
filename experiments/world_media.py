"""Animate world flights and the near-term atmosphere model.

    world_media.py flight --pilot models/world/pilot.pt --seed 920000001 --split val --out cumulus
    world_media.py flight --pilot classic --seed 920000001 --map none --out classic
    world_media.py atmosphere --sky val-00 --out atmosphere

Green always shows the simulator's real lift, which pilots never see. Gold shows the pilot's estimate.
Outputs go to docs/media/world, next to a manifest entry in cases.json.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np
from numba import njit, prange
from PIL import Image, ImageColor, ImageDraw
from roll_replays import dashed, font, plane, txt

from soaring_rl.world import air, feeds, fleet, lift
from soaring_rl.world import flight as f

OUT = fleet.ROOT / "docs/media/world"
LES = fleet.ROOT / "experiments/results/world/les"
INK, TEAL, SOFT, GRID, LIGHT, GOLD = (
    "#14334b",
    "#006d75",
    "#51697d",
    "#e2ebee",
    "#eff5f6",
    "#ac591d",
)
PALE, SLATE, CLIMB = "#c6e5e7", "#90a7b4", "#2f9e5f"
GREEN = ["#e0f0df", "#c2e4c5", "#9dd4a8", "#74c48e", "#55aa79", "#2f7f57"]
AMBER = ["#fff8e8", "#fdeac2", "#f9d48c", "#f1b556", "#dd8f31", "#b5691b"]
SINK = ["#9db7cf", "#c3d4e2", "#e3ebf1"]
CLOUD = ["#3f6f9b", "#6f95b7", "#9cb7ce", "#c5d5e2", "#e6edf3", "#ffffff"]
S, Q = f.S, f.Q
W, H = 1000, 650
COURSE = (480, 360)
SMALL = 224
OUTCOME = {
    f.FINISHED: ("finished", "Finished"),
    f.FIELD: ("field", "Field in reach at cutoff"),
    f.CRASHED: ("crashed", "Low with no field in reach"),
    f.TIMEOUT: ("timeout", "Time expired"),
}
TITLES = {
    "highcloud": "High cloud", "blue": "Blue day", "streets": "Cloud streets", "weak": "Weak day",
    "windy": "Windy day", "fading": "Fading day", "cumulus": "Cumulus day",
}  # fmt: skip


def blend(colors, n):
    """Spread a short colour ramp over n even steps."""
    rgb = np.array([ImageColor.getrgb(c) for c in colors], float)
    at = np.linspace(0, len(rgb) - 1, n)
    mix = np.stack([np.interp(at, np.arange(len(rgb)), rgb[:, k]) for k in range(3)], 1)
    return ["#{:02x}{:02x}{:02x}".format(*map(round, c)) for c in mix]


# Maps shown relative to their own spread: darker means better than the surroundings.
GUESS = blend(AMBER, 14)
REAL = blend(["#ffffff", *GREEN], 14)


def palette():
    colors = [INK, TEAL, SOFT, GRID, LIGHT, GOLD, CLIMB, "white", PALE, SLATE]
    rgb = [ImageColor.getrgb(c) for c in [*colors, *GREEN, *AMBER, *SINK, *CLOUD, *GUESS, *REAL]]
    for c in rgb[:7]:
        rgb.extend(tuple(round(ch * (1 - p) + 255 * p) for ch in c) for p in (0.25, 0.5, 0.75))
    # Light text edges on the dark header.
    for light in (rgb[7], rgb[8]):
        rgb.extend(
            tuple(round(a * (1 - p) + b * p) for a, b in zip(rgb[0], light, strict=True))
            for p in (0.25, 0.5, 0.75)
        )
    pal = Image.new("P", (1, 1))
    pal.putpalette([v for c in rgb for v in c])
    return pal


def ramp(a, cuts, colors, size):
    """Smoothly enlarge a field (row 0 is south), then paint it in flat steps."""
    big = Image.fromarray(np.asarray(a, np.float32)[::-1].copy()).resize(
        size, Image.Resampling.BICUBIC
    )
    table = np.array([ImageColor.getrgb(c) for c in colors], np.uint8)
    return Image.fromarray(table[np.digitize(np.asarray(big), cuts)])


def relative(a, colors, size):
    """Paint a map between its own 5th and 98th percentile."""
    lo, hi = np.percentile(a, [5, 98])
    hi = max(hi, lo + 1e-3)
    return ramp(a, np.linspace(lo, hi, len(colors) + 1)[1:-1], colors, size)


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{s:02}"


def date(day):
    return f"{day[:4]}-{day[4:6]}-{day[6:]}"


def pixels(points):
    return list(map(tuple, np.asarray(points).round().astype(int).tolist()))


def legend(d, y, items):
    """Right-aligned key: (name, colour), last item first."""
    x = 985
    for name, color in items:
        txt(d, x, y, name, 13, SOFT, False, "rm")
        x -= d.textlength(name, font=font(13, False)) + 8
        d.line((x - 18, y, x, y), color, 3)
        x -= 36


@njit(parallel=True)  # never cached: a cached copy would keep old sky code
def field(sky, vol, meta, x0, y0, z, t, dx, dy, wstar, top, step, nx, ny):
    """True vertical air speed on a horizontal grid centred at (x0, y0). Rendering only."""
    out = np.zeros((ny, nx), np.float32)
    for j in prange(ny):
        for i in range(nx):
            x, y = x0 + (i + 0.5 - nx / 2) * step, y0 + (j + 0.5 - ny / 2) * step
            out[j, i] = air.vertical(sky, vol, meta, x, y, z, t, dx, dy, wstar, top)
    return out


def volumes(split="train", only=None):
    """Recorded skies as Fleet expects them."""
    files = [LES / f"{only}.npy"] if only else sorted(LES.glob(f"{split}-[0-9][0-9].npy"))
    files = [p for p in files if p.with_suffix(".json").exists()]
    info = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    rows = np.array([[r["cell"], r["dz"], r["dt"], r["depth"], r["wstar"]] for r in info])
    return np.stack([np.load(p) for p in files]), rows


TRACK = "t x y h psi phi v te gnd top mode dx dy wst idx".split()


def record(pilot, seed, *, fleet_factory=fleet.Fleet, **kw):
    """Fly one seed and log it every second.

    Each 10 s decision is replayed on copies of the state and random stream for 1 to 9 seconds, so
    the flight itself is untouched.
    """
    flt = fleet_factory(1, queue=[seed], reward=dict(fleet.REWARD), **kw)
    cols = [S[k] for k in TRACK]
    rows, plans, maps = [flt.st[0, cols].copy()], [], []
    name, pr, sky = flt.names[0], flt.pr[0].copy(), flt.sky[0].copy()
    wp = np.c_[flt.wx[0], flt.wy[0]][: int(pr[Q["n_wp"]])]
    seen, done = None, []
    while flt.names[0] is not None:
        obs = flt.observe()
        kind, act = pilot(obs, flt)
        kind, act = np.asarray(kind, np.int64), np.asarray(act, float)
        if flt.estimator is not None and seen != flt.lift_at[0, 2] and flt.lift.any():
            seen = flt.lift_at[0, 2]
            maps.append((len(rows) - 1, flt.lift[0].copy(), flt.lift_at[0].copy()))
        best = np.zeros((3, 4))
        f.fields(flt.st[0], flt.pr[0], best)
        own = flt.st[0, [S["gx"], S["gy"], S["we"], S["wn"]]].copy()
        plans.append((len(rows) - 1, int(kind[0]), act[0].copy(), best, own))
        for k in range(1, flt.seconds):
            st, climbs, rng, rew = flt.st.copy(), flt.climbs.copy(), flt.rng.copy(), np.zeros(1)
            f.advance(
                st, flt.pr, flt.sky, flt.book.W, flt.vol, flt.meta, climbs, flt.wx, flt.wy,
                act, kind, flt.reward, rew, rng, k, flt.log,
            )  # fmt: skip
            if st[0, S["done"]] > 0.5:
                break
            rows.append(st[0, cols].copy())
        _, ended = flt.step(kind, act)
        rows.append(flt.st[0, cols].copy())
        ended = ended.copy()
        done += flt.finish()
        pilot.reset(ended)
    track = dict(zip(TRACK, np.array(rows).T, strict=True))
    result = {k: (v.item() if hasattr(v, "item") else v) for k, v in done[0].items()}
    return dict(
        track=track, plans=plans, maps=maps, name=name, pr=pr, sky=sky, wp=wp, result=result,
        vol=flt.vol, meta=flt.meta,
    )  # fmt: skip


def timeline(h, psi, broad, length=40):
    """Compress the flight and show its best climb at one second per frame."""
    n = len(h) - 1
    wide = np.linspace(0, n, min(broad, n + 1), dtype=int)
    if n <= length:
        return wide, None
    yaw = np.unwrap(psi)
    turns = np.flatnonzero(abs(yaw[length:] - yaw[:-length]) >= 1.5 * math.tau)
    if not len(turns):
        return wide, None
    gain = h[length:] - h[:-length]
    k = int(turns[np.argmax(gain[turns])])
    if gain[k] <= 0:
        return wide, None
    return np.union1d(wide, np.arange(k, k + length + 1)), (k, k + length)


class Scene:
    LOCAL = 1600.0  # metres across the close-up
    HOLD = 12  # frames between redraws of the sky over the whole course

    def __init__(self, r, label, title, frames=175, true_map=False):
        self.r, self.t = r, r["track"]
        t = self.t
        self.n = len(t["t"])
        self.xy = np.c_[t["x"], t["y"]]
        self.agl = t["h"] - t["gnd"]
        self.ticks, self.focus = timeline(t["h"], t["psi"], frames)
        self.has_map = bool(r["maps"])
        self.map_name = "TRUE LIFT MAP" if true_map else "PILOT'S LIFT MAP"
        self.marks = np.vstack((np.zeros(2), r["wp"]))
        lo = np.minimum(self.xy.min(0), np.minimum(self.marks.min(0), -3000)) - 2500
        hi = np.maximum(self.xy.max(0), np.maximum(self.marks.max(0), 3000)) + 2500
        self.mid = (lo + hi) / 2
        self.scale = float(min(COURSE[0] / (hi[0] - lo[0]), COURSE[1] / (hi[1] - lo[1])))
        self.step = 1000 * next(k for k in (5, 10, 20, 50) if k * 1000 * self.scale > 45)
        self.high = 500 * math.ceil(max(self.agl.max(), t["top"].max()) / 500)
        self.base, self.back, self.drawn = 604, None, -1
        self.gx = np.linspace(75, 964, self.n)
        self.static = self.frame(label, title)
        self.palette = palette()

    def gy(self, v):
        return self.base - 96 * np.clip(v, 0, self.high) / self.high

    def frame(self, label, title):
        name = self.r["name"]
        im = Image.new("RGB", (W, H), LIGHT)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 72), INK)
        txt(d, 24, 22, f"{label.upper()}    /    {name['glider']}", 14, PALE, True)
        place = f"{name['region'].capitalize()} {date(name['day'])}"
        txt(d, 23, 49, f"{title}   ·   {name['km']:.0f} km   ·   {place}", 22, "white", True)
        txt(d, 24, 94, "FULL COURSE", 15, INK, True)
        txt(d, 503, 94, "Green: real lift, hidden from the pilot", 13, SOFT, False, "rm")
        txt(d, 523, 94, "CLOSE-UP", 15, INK, True)
        if self.has_map:
            txt(d, 747, 94, "1.6 km across", 13, SOFT, False, "rm")
            txt(d, 761, 94, self.map_name, 15, INK, True)
            txt(d, 985, 94, "darker = better", 13, SOFT, False, "rm")
        else:
            txt(
                d,
                985,
                94,
                f"{self.LOCAL * 462 / SMALL / 1000:.1f} km across",
                13,
                SOFT,
                False,
                "rm",
            )
        txt(d, 24, 490, "HEIGHT ABOVE GROUND   /   m", 15, INK, True)
        legend(
            d,
            490,
            [
                ("300 m reserve", GOLD),
                ("top of usable lift", SLATE),
                ("climbing", CLIMB),
                ("cruising", TEAL),
            ],
        )
        d.rectangle((75, self.base - 96, 964, self.base), "white")
        for v in (0, self.high // 2, self.high):
            txt(d, 64, self.gy(v), v, 13, SOFT, False, "rm")
            d.line((75, self.gy(v), 964, self.gy(v)), GRID)
        for k in range(5):
            txt(d, 75 + 889 * k / 4, 627, clock((self.n - 1) * k / 4), 13, SOFT, False, "mm")
        d.line(pixels(np.c_[self.gx, self.gy(self.t["top"])][::20]), SLATE, 2)
        for x in range(75, 960, 10):
            d.line((x, self.gy(300), x + 5, self.gy(300)), GOLD)
        return im

    def lift(self, i, centre, step, nx, ny, z):
        t, r = self.t, self.r
        return field(
            r["sky"], r["vol"], r["meta"], centre[0], centre[1], z, t["t"][i], t["dx"][i], t["dy"][i],
            t["wst"][i], t["top"][i], step, nx, ny,
        )  # fmt: skip

    def course(self, i, frame):
        w, h = COURSE
        if frame // self.HOLD != self.drawn:
            self.drawn = frame // self.HOLD
            a = self.lift(i, self.mid, 2 / self.scale, w // 2, h // 2, 0.5 * self.t["top"][i])
            self.back = ramp(a, (0.5, 1.2, 2.2), ["white", *GREEN[:3]], (w, h))
        im = self.back.copy()
        d = ImageDraw.Draw(im)

        def at(p):
            return (np.asarray(p) - self.mid) * [self.scale, -self.scale] + [w / 2, h / 2]

        m = at(self.marks)
        for a, b in zip(m, m[1:]):
            dashed(d, a, b)
        q = 3000 * self.scale
        d.ellipse((m[0][0] - q, m[0][1] - q, m[0][0] + q, m[0][1] + q), outline=GOLD, width=2)
        path = at(np.vstack((self.xy[:i:4], self.xy[i])))
        if len(path) > 1:
            d.line(pixels(path), TEAL, 2, joint="curve")
        shown = {}
        for j, p in enumerate(self.marks[:-1]):
            shown.setdefault(tuple(np.round(p)), []).append("S" if j == 0 else str(j))
        for p, names in shown.items():
            x, y = at(p)
            s = ",".join(names)
            q = 10 + 4 * (len(s) - 1)
            d.rounded_rectangle((x - q, y - 10, x + q, y + 10), 10, INK, "white", 2)
            txt(d, x, y - 1, s, 12, "white", True, "mm")
        k = self.plan(i)
        if k[1] == f.LAND:
            x, y = at(k[4][:2] + k[3][0, :2])
            d.rectangle((x - 5, y - 5, x + 5, y + 5), GOLD, "white", 2)
        bar = self.step * self.scale
        d.rectangle((5, h - 33, 20 + bar, h - 4), "white")
        d.line((11, h - 10, 11 + bar, h - 10), INK, 2)
        txt(d, 10, h - 23, f"{self.step // 1000} km", 12, SOFT)
        x, y = path[-1]
        d.ellipse((x - 6, y - 6, x + 6, y + 6), TEAL, "white", 2)
        return im

    def plan(self, i):
        p = self.r["plans"]
        return p[min(i // 10, len(p) - 1)]

    def close(self, i):
        w, h = (SMALL if self.has_map else 462), SMALL
        scale = SMALL / self.LOCAL
        here = self.xy[i]
        a = self.lift(i, here, 4 / scale, w // 4, h // 4, self.agl[i])
        im = ramp(a, (0.4, 1.0, 1.8, 2.7, 3.8), ["white", *GREEN[:5]], (w, h))
        d = ImageDraw.Draw(im)
        # The trail is drawn relative to the moving air, so circles close up.
        j = np.arange(max(0, i - 110), i + 1)
        drift = np.c_[self.t["dx"][i] - self.t["dx"][j], self.t["dy"][i] - self.t["dy"][j]]
        p = (self.xy[j] + drift - here) * [scale, -scale] + [w / 2, h / 2]
        if len(p) > 1:
            d.line(pixels(p), TEAL, 3, joint="curve")
        plane(d, w / 2, h / 2, self.t["psi"][i], TEAL)
        return im

    def estimate(self, i):
        past = [m for m in self.r["maps"] if m[0] <= i]
        if not past:
            im = Image.new("RGB", (SMALL, SMALL), "white")
            txt(
                ImageDraw.Draw(im),
                SMALL / 2,
                SMALL / 2,
                "Waiting for the first map",
                14,
                SOFT,
                False,
                "mm",
            )
            return im
        _, m, seen = past[-1]
        _, kind, act, fields, own = self.plan(i)
        im = relative(lift.unscaled(m[0]), GUESS, (SMALL, SMALL))
        d = ImageDraw.Draw(im)
        scale = SMALL / (feeds.N * feeds.D)
        # The picture is carried along with the wind the pilot estimates.
        o = seen[:2] + own[2:] * (self.t["t"][i] - seen[2])

        def at(p):
            return (np.asarray(p) - o) * [scale, -scale] + [SMALL / 2, SMALL / 2]

        x, y = at(self.xy[i])
        goal = self.r["wp"][min(int(self.t["idx"][i]), len(self.r["wp"]) - 1)] - self.xy[i]
        u = goal / (np.hypot(*goal) + 1e-6)
        far = min(np.hypot(*goal) * scale, 330)
        dashed(d, (x, y), (x + u[0] * far, y - u[1] * far))
        if kind == f.CRUISE:
            b = math.atan2(u[0], u[1]) + act[0]
            q = (x + 46 * math.sin(b), y - 46 * math.cos(b))
            d.line((x, y, *q), TEAL, 3)
            d.ellipse((q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3), TEAL)
        for c, e in enumerate(fields):
            chosen = kind == f.LAND and c == 0
            if e[3] > 150 or chosen:
                fx, fy = at(own[:2] + e[:2])
                fill = GOLD if chosen else "white"
                d.rectangle((fx - 4, fy - 4, fx + 4, fy + 4), fill, INK)
        d.ellipse((x - 6, y - 6, x + 6, y + 6), TEAL, "white", 2)
        d.rectangle((4, SMALL - 29, 16 + 5000 * scale, SMALL - 4), "white")
        d.line((10, SMALL - 9, 10 + 5000 * scale, SMALL - 9), INK, 2)
        txt(d, 10, SMALL - 20, "5 km", 12, SOFT)
        return im

    def draw(self, frame):
        i = int(self.ticks[frame])
        t = self.t
        im = self.static.copy()
        d = ImageDraw.Draw(im)
        im.paste(self.course(i, frame), (23, 111))
        im.paste(self.close(i), (523, 111))
        if self.has_map:
            im.paste(self.estimate(i), (761, 111))
        _, kind, _, fields, _ = self.plan(i)
        mode = {
            f.CRUISE: "Cruise",
            f.LEFT: "Circle left",
            f.RIGHT: "Circle right",
            f.LAND: "Go to a field",
        }[kind]
        status = "On task"
        if self.focus and self.focus[0] <= i <= self.focus[1]:
            status = "Best climb  ·  slow replay"
        if i == self.n - 1:
            status = OUTCOME[self.r["result"]["outcome"]][1]
        txt(d, 976, 20, status, 16, PALE, True, "rm")
        txt(d, 976, 49, clock(i), 25, "white", True, "rm")
        reach = fields[0, 3] > 150
        cells = [
            ("Plan", mode), ("Height above ground", f"{self.agl[i]:.0f} m"),
            ("Airspeed", f"{3.6 * t['v'][i]:.0f} km/h"), ("Vario", f"{t['te'][i]:+.1f} m/s"),
            ("Bank", f"{math.degrees(t['phi'][i]):+.0f}°"),
            ("Safest field", f"{fields[0, 2] / 1000:.1f} km away" if reach else "none in reach"),
        ]  # fmt: skip
        for c, (a, b) in enumerate(cells):
            x, y = 524 + 162 * (c % 3), 362 + 58 * (c // 3)
            txt(d, x, y, a, 14, SOFT)
            txt(d, x, y + 22, b, 18, INK, True)
        if i:
            m = t["mode"][: i + 1]
            turn = (m == f.LEFT) | (m == f.RIGHT)
            for a in np.split(np.arange(i + 1), np.flatnonzero(np.diff(turn.astype(int))) + 1):
                color = CLIMB if turn[a[-1]] else TEAL
                a = np.r_[max(a[0] - 1, 0), a]
                p = np.c_[self.gx[a], self.gy(self.agl[a])]
                d.line(pixels(np.r_[p[:-1:8], p[-1:]]), color, 3)
        x, y = self.gx[i], self.gy(self.agl[i])
        d.ellipse((x - 4, y - 4, x + 4, y + 4), TEAL)
        return im.quantize(palette=self.palette, dither=Image.Dither.NONE)

    def save(self, path):
        frames = [self.draw(k) for k in range(len(self.ticks))]
        write(frames, path, [700] + [85] * (len(frames) - 2) + [2500])


def write(frames, path, durations):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        disposal=1,
        duration=durations,
        optimize=True,
    )
    with Image.open(path) as im:
        assert im.n_frames == len(frames)
    print(path, f"{path.stat().st_size / 1e6:.2f} MB", len(frames), "frames", flush=True)


def note(key, row):
    path = OUT / "cases.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old[key] = row
    path.write_text(json.dumps(old, indent=2) + "\n")


def verify_replay(path, result):
    """Fail before publishing a replay whose outcome or trajectory summary drifted."""
    with path.open(newline="") as src:
        rows = [r for r in csv.DictReader(src) if int(r["seed"]) == result["seed"]]
    if len(rows) != 1:
        raise ValueError(f"Expected one scored row for seed {result['seed']}")
    row = rows[0]
    for key in ("region", "day", "glider", "condition", "les"):
        if str(result[key]) != row[key]:
            raise ValueError(f"Different scenario in {key}")
    for key in ("hour", "km", "outcome", "limit", "seconds", "circle_s", "cruise_s", "low_s",
                "circles", "low", "done_km", "overrides"):
        if key == "overrides" and key not in row:
            continue  # Recorded only since the robustness experiment.
        if not math.isclose(float(result[key]), float(row[key]), abs_tol=0.01, rel_tol=0):
            raise ValueError(f"Replay drift in {key}: {result[key]} vs {row[key]}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flight(a):
    from world_robustness import SENSOR
    from world_tools import Classic, Network
    from world_transfer import digest

    from soaring_rl.world.policy import load

    if a.sensor is not None and a.sensor not in SENSOR:
        raise ValueError(f"Unknown sensor configuration. Choose one of {', '.join(SENSOR)}")
    settings = SENSOR.get(a.sensor, {})
    if a.weather:
        fleet.Book._cache = fleet.Book(a.weather)
        fleet._STARTS.clear()
    run = {}
    if a.pilot != "classic":
        actor, run = load(a.pilot, a.device)
    seconds = run.get("seconds", 10)
    every = a.every or max(1, round(run.get("every", 24) * 10 / seconds))
    if a.map is None:
        a.map = run.get("map", "learned")
    est = None
    if a.map == "true":
        est = lift.Perfect()
    elif a.map != "none":
        est = lift.load(None if a.map == "learned" else a.map, a.device)
    if a.pilot == "classic":
        pilot = Classic(use_map=est is not None)
    else:
        pilot = Network(actor, a.device)
    kw = dict(split=a.split, estimator=est, every=every, seconds=seconds, shift=a.shift, **settings)
    if a.les:
        kw |= dict(volumes=volumes(a.les_split), les=1.0)
    if a.glider is not None:
        kw["gliders"] = (a.glider,)
    if a.regions:
        kw["regions"] = tuple(a.regions.split(","))
    if a.condition:
        kw["condition"] = a.condition
    r = record(pilot, a.seed, **kw)
    verified = verify_replay(a.scored, r["result"]) if a.scored else None
    title = a.title or TITLES[r["name"]["condition"]]
    label = a.label or ("Conventional pilot" if a.pilot == "classic" else "Learned pilot")
    scene = Scene(r, label, title, a.frames, a.map == "true")
    scene.save(OUT / f"{a.out}.gif")
    row = r["result"] | dict(
        outcome=OUTCOME[r["result"]["outcome"]][0], pilot=Path(a.pilot).name, map=a.map, split=a.split,
        frames=len(scene.ticks), every=every, seconds_per_plan=seconds, shift=a.shift, scored_sha256=verified,
          settings=settings, weights=digest(a.pilot) if a.pilot != "classic" else None,
    )  # fmt: skip
    note(a.out + ".gif", row)
    print(json.dumps(row))


def correlate(p, y):
    p, y = p.ravel() - p.mean(), y.ravel() - y.mean()
    return float((p * y).sum() / math.sqrt((p * p).sum() * (y * y).sum() + 1e-12))


def matching(info, first, **kw):
    """A flight on the recorded day, for its forecast and satellite settings."""
    b = fleet.Book.load()
    pool = fleet.starts(info["split"])
    for seed in range(first, first + 200_000):
        i, h = pool[np.random.default_rng([seed, 8151]).integers(len(pool))]
        if (
            str(b.day[i]) == info["day"]
            and str(b.region[i]) == info["region"]
            and h == info["hour"]
        ):
            return fleet.Fleet(
                1, queue=[seed], reward=dict(fleet.REWARD), split=info["split"], les=1.0, **kw
            )
    raise SystemExit("No matching start found")


def advance_camera(s, dt, velocity):
    """Advect the camera and preserve scan positions when skipping flight steps."""
    now = s[S["t"]]
    first = math.floor((now - dt) / 300) + 1
    last = math.floor(now / 300)
    for axis, (at, move) in enumerate(zip((S["dx"], S["dy"]), velocity, strict=True)):
        s[at] += move * dt
        for n in range(max(first, last - f.SCANS + 1), last + 1):
            slot = S["scan_0_x"] + 2 * (n % f.SCANS) + axis
            s[slot] = s[at] - move * (now - 300 * n)


def watch_sky(a):
    """Look at one recorded sky from a spot that drifts with the wind, with the weather feeds alone."""
    info = json.loads((LES / f"{a.sky}.json").read_text())
    vol, meta = volumes(only=a.sky)
    flt = matching(info, a.seed, estimator=lift.load(a.lift, a.device), volumes=(vol, meta))
    s, p, k, grid = flt.st[0], flt.pr[0], flt.sky[0], flt.book.W
    p[Q["sat_drop"]] = 0.0
    # Align the simulation clock so the recording plays forwards from its start.
    loop = 2 * (vol.shape[1] - 1) * meta[0, 2]
    zero = math.ceil(s[S["t"]] / loop) * loop
    s[S["x"]] = s[S["y"]] = 0.0
    begin, out, n = None, [], feeds.N * 10
    for m in np.arange(a.start * 60, a.stop * 60 + 1, a.step):
        dt = zero + m - s[S["t"]]
        s[S["t"]] += dt
        f.refresh(s, p, k, grid)
        advance_camera(s, dt, f.drift(s))
        if begin is None:
            begin = s[S["dx"]], s[S["dy"]]
        s[S["x"]], s[S["y"]] = s[S["dx"]] - begin[0], s[S["dy"]] - begin[1]
        f.refresh(s, p, k, grid)
        s[S["gx"]], s[S["gy"]] = s[S["x"]], s[S["y"]]
        # The wind a glider would measure halfway up.
        z = 0.5 * s[S["top"]]
        s[S["we"]] = f.profile(z, *(s[S[f"u{q}"]] for q in range(4)))
        s[S["wn"]] = f.profile(z, *(s[S[f"v{q}"]] for q in range(4)))
        flt.look(truth=True)
        w = field(
            k, vol, meta, s[S["gx"]], s[S["gy"]], 0.5 * s[S["top"]], s[S["t"]], s[S["dx"]], s[S["dy"]],
            s[S["wst"]], s[S["top"]], 100.0, n, n,
        )  # fmt: skip
        scan = math.floor((s[S["t"]] - p[Q["delay"]]) / 300.0) * 300.0
        guess, truth, cloud = lift.unscaled(flt.lift[0]), flt.truth[0].copy(), flt.maps[0, 0].copy()
        out.append(
            dict(
                minute=m / 60, w=w, cloud=cloud, guess=guess, truth=truth, age=(s[S["t"]] - scan) / 60,
                now=correlate(guess[0], truth[0]), later=correlate(guess[1], truth[1]), picture=correlate(cloud, truth[1]),
            )
        )  # fmt: skip
    return info, out


def atmosphere(a):
    info, shots = watch_sky(a)
    pal = palette()
    size, gap, left, y0, y1 = 231, 12, 20, 122, 378
    b0, b1 = y1 + 22, y1 + 112
    xs = [left + c * (size + gap) for c in range(4)]
    still = Image.new("RGB", (W, b1 + 38), LIGHT)
    d = ImageDraw.Draw(still)
    d.rectangle((0, 0, W, 72), INK)
    fresh = info["split"] != "train"
    origin = "SKY NEVER USED IN TRAINING" if fresh else "SKY FROM THE TRAINING SET"
    txt(
        d, 24, 22, f"NEAR-TERM ATMOSPHERE MODEL    /    24 × 24 KM    /    {origin}", 14, PALE, True
    )
    place = f"{info['region'].capitalize()} {date(info['day'])}"
    txt(d, 23, 49, f"{place}   ·   thermals to {info['depth']:.0f} m", 22, "white", True)
    heads = ["SIMULATED AIR", "CLOUD PICTURE", "LIFT FORECAST", "WHAT HAPPENED"]
    subs = ["updrafts at 100 m detail", "", "10 minutes ahead, darker = better", ""]
    for x, h, s in zip(xs, heads, subs, strict=True):
        txt(d, x, 90, h, 14, INK, True)
        txt(d, x, 109, s, 13, SOFT)
    txt(d, left, y1, "FORECAST SKILL   /   pattern correlation", 15, INK, True)
    legend(d, y1, [("raw cloud picture", SLATE), ("10 minutes ahead", GOLD), ("now", TEAL)])
    d.rectangle((60, b0, 975, b1), "white")
    t = np.array([q["minute"] for q in shots])
    values = np.array([[q[key] for q in shots] for key in ("picture", "now", "later")])
    low = -0.25 if values.min() < -0.03 else 0.0
    for v in (0, 0.5, 1):
        y = b1 - (b1 - b0) * (v - low) / (1 - low)
        d.line((60, y, 975, y), GRID)
        txt(d, 50, y, v, 13, SOFT, False, "rm")
    gx = 60 + 915 * (t - t[0]) / (t[-1] - t[0])
    gy = b1 - (b1 - b0) * (np.clip(values, low, 1) - low) / (1 - low)
    for v in np.linspace(0, t[-1] - t[0], 6):
        txt(d, 60 + 915 * v / (t[-1] - t[0]), b1 + 17, f"{v:.0f} min", 13, SOFT, False, "mm")
    frames, gains = [], []
    guesses, truths = (np.stack([q[key][1] for q in shots]) for key in ("guess", "truth"))
    for n, q in enumerate(shots):
        im = still.copy()
        d = ImageDraw.Draw(im)
        txt(d, 976, 49, clock(60 * (t[n] - t[0]))[2:], 25, "white", True, "rm")
        txt(d, xs[1], 109, f"taken {q['age']:.0f} minutes ago", 13, SOFT)
        real = [GREEN[0], *GREEN[2:]]
        pics = [
            ramp(
                q["w"],
                (-1.0, -0.6, -0.25, 0.4, 1.0, 1.8, 2.7, 3.8),
                [*SINK, "white", *real],
                (size, size),
            ),
            ramp(q["cloud"], (0.12, 0.25, 0.4, 0.55, 0.75), CLOUD, (size, size)),
            relative(guesses[n], GUESS, (size, size)),
            relative(truths[n], REAL, (size, size)),
        ]
        # Outline the forecast's best tenth on both maps, so hits and misses show.
        best = guesses[n] >= np.percentile(guesses[n], 90)
        gains.append((truths[n][best].mean(), truths[n].mean()))
        big = Image.fromarray(guesses[n][::-1].copy()).resize(
            (size, size), Image.Resampling.BICUBIC
        )
        big = np.asarray(big) >= np.percentile(guesses[n], 90)
        inner = big.copy()
        for axis in (0, 1):
            for way in (-1, 1):
                inner &= np.roll(big, way, axis)
        edge = Image.fromarray((big & ~inner).astype(np.uint8) * 255)
        for pic in pics[2:]:
            pic.paste(ImageColor.getrgb(INK), (0, 0), edge)
        txt(
            d,
            xs[3],
            109,
            f"inside lines {gains[-1][0]:.1f}, average {gains[-1][1]:.1f} m/s",
            13,
            SOFT,
        )
        for x, p in zip(xs, pics, strict=True):
            im.paste(p, (x, y0))
        for line, color in zip(gy, (SLATE, TEAL, GOLD), strict=True):
            if n:
                d.line(pixels(np.c_[gx[: n + 1], line[: n + 1]]), color, 3)
            d.ellipse((gx[n] - 4, line[n] - 4, gx[n] + 4, line[n] + 4), color)
        frames.append(im.quantize(palette=pal, dither=Image.Dither.NONE))
    write(frames, OUT / f"{a.out}.gif", [600] + [130] * (len(frames) - 2) + [1800])
    mean = dict(
        zip(("cloud_picture", "now", "in_10_min"), values.mean(1).round(3).tolist(), strict=True)
    )
    row = dict(
        sky=a.sky,
        day=info["day"],
        region=info["region"],
        minutes=float(t[-1] - t[0]),
        **mean,
        used_in_training=not fresh,
        lift_network="models/world/lift.pt" if a.lift is None else Path(a.lift).name,
        climb_in_best_tenth=round(float(np.mean([g[0] for g in gains])), 3),
        climb_on_average=round(float(np.mean([g[1] for g in gains])), 3),
        note="Usable climb 10 minutes later, after a circling glider's own sink, averaged over 1 km cells. "
        "Each map is coloured relative to its own spread. Lines mark the forecast's best tenth.",
    )
    note(a.out + ".gif", row)
    print(json.dumps(row))
    poster(a, info)


def poster(a, info):
    """One moment of the large-eddy sky from above and from the side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    vol = np.load(LES / f"{a.sky}.npy", mmap_mode="r")
    w = vol[min(len(vol) - 1, int(a.start * 60 / info["dt"]))] / 1000.0
    nz, ny, nx = w.shape
    km, dz = info["cell"] / 1000, info["dz"]
    k = int(0.5 * info["depth"] / dz)
    # Cut through the row with the most strong lift.
    row = int(np.argmax(np.sort(w[k], 1)[:, -12:].mean(1)))
    cmap = LinearSegmentedColormap.from_list(
        "air", ["#33638d", "#9db7cf", "#ffffff", "#74c48e", "#1f6b45"]
    )
    look = dict(origin="lower", cmap=cmap, norm=TwoSlopeNorm(0, -3, 5), interpolation="bilinear")
    fig, ax = plt.subplots(
        1, 2, figsize=(12, 5.2), width_ratios=[1, 1.4], facecolor=LIGHT, layout="constrained"
    )
    ax[0].imshow(w[k], extent=(0, nx * km, 0, ny * km), **look)
    ax[0].axhline((row + 0.5) * km, color=GOLD, lw=1.5, ls="--")
    ax[0].set(xlabel="East (km)", ylabel="North (km)")
    ax[0].set_title(f"From above, at {(k + 0.5) * dz:.0f} m", loc="left", color=INK, weight="bold")
    im = ax[1].imshow(w[:, row], extent=(0, nx * km, 0, nz * dz), aspect="auto", **look)
    ax[1].axhline(info["depth"], color=SOFT, lw=1.2, ls=":")
    ax[1].text(0.2, info["depth"] + 25, "top of the mixed layer", color=SOFT, fontsize=10)
    ax[1].set_ylim(0, min(nz * dz, 1.35 * info["depth"]))
    ax[1].set(xlabel="East (km)", ylabel="Height above ground (m)")
    ax[1].set_title("From the side, along the dashed line", loc="left", color=INK, weight="bold")
    fig.colorbar(im, ax=ax, label="Vertical air speed (m/s)", shrink=0.9, ticks=range(-3, 6))
    title = f"Simulated thermals   ·   {info['region'].capitalize()} {date(info['day'])}"
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, weight="bold")
    for x in ax:
        x.tick_params(colors=SOFT)
        for s in x.spines.values():
            s.set_color("#c9d6dc")
    path = OUT / f"{a.out}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(path, f"{path.stat().st_size / 1e6:.2f} MB")


def options():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="what", required=True)
    q = sub.add_parser("flight")
    q.add_argument("--pilot", default="classic", help="saved pilot (.pt) or 'classic'")
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--split", default="val")
    q.add_argument(
        "--map", help="learned, true, none or a path to a lift network (default from checkpoint)"
    )
    q.add_argument(
        "--every", type=int, help="decisions between lift maps (default from checkpoint)"
    )
    q.add_argument("--scored", type=Path, help="require a matching scored CSV row before writing")
    q.add_argument("--weather", type=Path, help="optional separate HRRR book for this replay")
    q.add_argument("--shift", type=float, default=0.0)
    q.add_argument("--sensor", help="robustness setting, e.g. ground, high40, margin or unguarded")
    q.add_argument("--les", action="store_true", help="fly through a recorded large-eddy sky")
    q.add_argument("--les-split", default="train")
    q.add_argument("--glider", type=int, help="index into gliders.NAMES")
    q.add_argument("--regions", default="", help="comma-separated")
    q.add_argument(
        "--condition", default="", help="must match the scored panel: it changes the seed's draw"
    )
    q.add_argument("--title", default="")
    q.add_argument("--label", default="")
    q.add_argument("--frames", type=int, default=175)
    q.add_argument("--device", default="cuda")
    q.add_argument("--out", required=True)
    q = sub.add_parser("atmosphere")
    q.add_argument("--sky", default="val-00", help="recording in experiments/results/world/les")
    q.add_argument("--lift", default=None, help="lift network, default models/world/lift.pt")
    q.add_argument("--seed", type=int, default=0)
    # Recordings last 40 minutes. This window leaves room for the delayed picture and the forecast.
    q.add_argument("--start", type=float, default=14)
    q.add_argument("--stop", type=float, default=29)
    q.add_argument("--step", type=float, default=15, help="seconds between frames")
    q.add_argument("--device", default="cuda")
    q.add_argument("--out", default="atmosphere")
    return p


if __name__ == "__main__":
    args = options().parse_args()
    {"flight": flight, "atmosphere": atmosphere}[args.what](args)
