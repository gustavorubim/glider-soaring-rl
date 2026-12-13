"""Render fixed-scale course comparisons and 1 Hz control details from the scored data."""

import json
import math
from functools import lru_cache
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from roll_analysis import RAW, REPORT

W, H = 1536, 896
ARMS = ["original", "filter", "hold"]
LABEL = ["Original", "Bank filter", "Two-second hold"]
COL = ["#2252ab", "#00775c", "#b24b15"]
INK = "#142e42"
GRAY = "#4c6576"
PAPER = "#f1f5f6"
LIGHT = "#dbe5e9"
RED = "#b83243"


@lru_cache
def font(size, bold):
    path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    if not path.exists():
        from matplotlib.font_manager import FontProperties, findfont

        path = findfont(FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(str(path), size)


def txt(d, x, y, s, size=21, color=INK, bold=False, anchor="lm"):
    d.text((x, y), str(s), font=font(size, bold), fill=color, anchor=anchor)


def clock(s):
    return f"{int(s) // 60}:{int(s) % 60:02}"


def load(seed, pilot, arm, raw=RAW, report=REPORT):
    with np.load(raw / f"{seed}-{pilot}-{arm}.npz") as z:
        r = json.loads(str(z["row"]))
        row = pd.read_csv(report / "flights.csv")
        scored = row[(row.seed == seed) & (row.agent == pilot) & (row.arm == arm)].iloc[0]
        assert (
            scored.fingerprint == r["fingerprint"]
            and scored.seconds == r["seconds"]
            and scored.outcome == r["outcome"]
        )
        s = dict(zip(z["fields"], z["trace"].T, strict=True))
        for j, k in enumerate(["x", "y", "alt", "bank", "speed", "heading"]):
            s[k] = np.r_[z["initial"][j], s[k]]
        return dict(s=s, row=r, way=z["waypoints"], th=z["thermals"], bounds=z["bounds"])


def dashed(d, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = max(1, round(math.hypot(dx, dy) / 14))
    for j in range(n):
        d.line([(a[0] + dx * i / n, a[1] + dy * i / n) for i in (j, j + 0.57)], "#90a7b4", 2)


def plane(d, x, y, h, col):
    # Nose points along the logged air-relative heading. Symbol size is illustrative.
    def pt(u, v):
        return x + math.cos(h) * u - math.sin(h) * v, y + math.sin(h) * u + math.cos(h) * v

    v = [
        pt(a, b)
        for a, b in [
            (0, -14),
            (2, -6),
            (19, -3),
            (19, 0),
            (2, -1),
            (1, 10),
            (6, 11),
            (6, 13),
            (-6, 13),
            (-6, 11),
            (-1, 10),
            (-2, -1),
            (-19, 0),
            (-19, -3),
            (-2, -6),
        ]
    ]
    d.line(v + [v[0]], "white", 5, joint="curve")
    d.polygon(v, col, outline=INK)


def route(data, span, center, j, t, detail):
    s, r, way = data["s"], data["row"], data["way"]
    col = COL[j]
    end = int(r["seconds"])
    t = min(t, end)
    size = 478
    frame = Image.new("RGB", (size, 423), "white")
    d = ImageDraw.Draw(frame)
    scale = 396 / span
    cx, cy = (s["x"][t], s["y"][t]) if detail else center

    def project(a, b):
        return (239 + (a - cx) * scale, 211 - (b - cy) * scale)

    # Draw a ground-fixed grid at the same spacing in all three views.
    grid = 500 if detail else (5000 if span < 55000 else 10000)
    for ix in range(int(cx / grid) - 12, int(cx / grid) + 13):
        x = project(ix * grid, 0)[0]
        d.line((x, 0, x, 423), "#edf2f5")
    for iy in range(int(cy / grid) - 12, int(cy / grid) + 13):
        y = project(0, iy * grid)[1]
        d.line((0, y, 478, y), "#edf2f5")
    if detail:
        x0, y0, x1, y1 = data["bounds"]
        x, y, rad, base, _, phase, freq = data["th"].T
        x = (x + (s["drift_x"][t - 1] if t else 0) - x0) % (x1 - x0) + x0
        y = (y + (s["drift_y"][t - 1] if t else 0) - y0) % (y1 - y0) + y0
        strength = base * (1 + 0.75 * np.sin(phase + freq * (5 * (max(t - 1, 0) // 5))))
        for k in np.flatnonzero(
            (abs(x - cx) < span * 0.65 + rad) & (abs(y - cy) < span * 0.55 + rad)
        ):
            u, v = project(x[k], y[k])
            for factor, opacity in [(1, 0.24), (0.65, 0.44), (0.3, 0.66)]:
                rr = rad[k] * scale * factor
                c = tuple(
                    int(255 - z * opacity * min(strength[k] / 2.4, 1)) for z in (185, 80, 140)
                )
                d.ellipse((u - rr, v - rr, u + rr, v + rr), fill=c)
    pts = [project(x, y) for x, y, _ in way]
    for a, b in zip(pts, pts[1:]):
        if not detail:
            dashed(d, a, b)
    for k, (u, v) in enumerate(pts[:-1]):
        if detail:
            continue
        rr = max(5, way[k, 2] * scale)
        d.ellipse((u - rr, v - rr, u + rr, v + rr), outline="#9fb0b9", width=2)
        label = "S" if k == 0 else str(k)
        d.ellipse((u - 10, v - 10, u + 10, v + 10), INK)
        txt(d, u, v - 1, label, 14, "white", True, "mm")
    lo = max(0, t - 95) if detail else 0
    if t > lo:
        x, y = project(s["x"][lo : t + 1], s["y"][lo : t + 1])
        d.line(list(zip(x, y)), col, 3 if detail else 2)
    u, v = project(s["x"][t], s["y"][t])
    if t >= end:
        d.ellipse((u - 8, v - 8, u + 8, v + 8), col if r["finish"] else RED, "white", 2)
    else:
        plane(d, u, v, s["heading"][t], col)
    distance = 500 if detail else (5000 if span > 23000 else 2000)
    d.rectangle((7, 384, 26 + max(63, distance * scale), 420), "white")
    d.line((16, 411, 16 + distance * scale, 411), INK, 3)
    txt(d, 16, 395, "500 m" if detail else f"{distance // 1000} km", 15)
    txt(d, 452, 21, "N ↑", 15, GRAY, True, "mm")
    return frame


def scene(tracks, detail=False, offset=0, labels=LABEL, detail_title=None):
    a = tracks[0]
    r = a["row"]
    seed = r["seed"]
    xy = np.vstack([np.c_[f["s"]["x"], f["s"]["y"]] for f in tracks] + [a["way"][:, :2]])
    center = (xy.min(0) + xy.max(0)) / 2
    span = 2400 if detail else max(np.ptp(xy, axis=0)) * 1.12
    duration = 120 if detail else int(max(f["row"]["seconds"] for f in tracks))
    top = math.ceil(max(max(f["s"]["alt"]) for f in tracks) / 250) * 250
    canvas = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(canvas)
    txt(
        d,
        30,
        28,
        f"{r['agent'].upper()}    /    {r['family'].upper()}    /    SEED {seed}",
        18,
        GRAY,
        True,
    )
    txt(
        d,
        28,
        73,
        (
            detail_title
            or ("Two minutes around a climb" if offset else "First two minutes of bank control")
        )
        if detail
        else f"{r['km']:.1f} km circuit   ·   {len(a['way']) - 2} turnpoint"
        + ("s" if len(a["way"]) != 3 else ""),
        36,
        INK,
        True,
    )
    txt(d, 1505, 30, "ELAPSED   MIN : SEC", 15, GRAY, True, "rm")
    for j in range(3):
        x = 27 + 500 * j
        d.rounded_rectangle((x, 115, x + 482, 823), radius=12, fill="white")
        txt(d, x + 14, 148, labels[j], 25, COL[j], True)
        d.line((x + 14, 176, x + 468, 176), LIGHT, 2)
        for line in (0, 0.5, 1):
            y = 677 + 102 * line
            d.line((x + 64, y, x + 463, y), LIGHT, 1)
            val = round((0.5 - line) * 120) if detail else int(top * (1 - line))
            txt(d, x + 55, y, f"{val}°" if detail else val, 15, GRAY, False, "rm")
        if not detail:
            y = 779 - 300 * 102 / top
            d.line((x + 64, y, x + 463, y), "#d38e8f", 2)
        for frac in (0, 0.5, 1):
            txt(d, x + 64 + 399 * frac, 800, clock(offset + duration * frac), 15, GRAY, False, "mm")
    note = (
        "Moving view   ·   Green discs show simulated thermal radii and relative strength. Wing angle follows achieved bank."
        if detail
        else "North up   ·   Dashed route from S through numbered turns and back. Red line marks 300 m. Paths stop at the recorded endpoint."
    )
    txt(d, 30, 858, note, 19, GRAY)

    def draw(t):
        t += offset
        pic = canvas.copy()
        d = ImageDraw.Draw(pic)
        txt(d, 1505, 72, clock(t), 38, INK, True, "rm")
        for j, f in enumerate(tracks):
            x = 27 + 500 * j
            R, s = f["row"], f["s"]
            k = min(t, int(R["seconds"]))
            finished = k >= R["seconds"]
            label = (
                ("Finished" if R["finish"] else "Landed out" if R["landout"] else "Timeout")
                if finished
                else ("Guidance" if k and s["guided"][k - 1] else "Policy")
            )
            if not finished and k and "modes" in f:
                label = f["modes"][k - 1].title()
            c = RED if finished and not R["finish"] else INK
            txt(d, x + 463, 148, label, 20, c, True, "rm")
            pic.paste(route(f, span, center, j, t, detail), (x + 2, 181))
            if detail:
                txt(d, x + 16, 635, f"Bank   {round(s['bank'][k]):+d}°", 21, INK, True)
                txt(d, x + 460, 635, f"{s['alt'][k]:,.0f} m", 19, GRAY, True, "rm")
                h = np.radians(s["bank"][k])
                dx, dy = 62 * np.cos(h), 62 * np.sin(h)
                d.line((x + 241 - dx, 625 - dy, x + 241 + dx, 625 + dy), COL[j], 5)
                d.ellipse((x + 234, 618, x + 248, 632), INK)
                yy = 728 - 102 * s["bank"][offset : k + 1] / 120
            else:
                txt(d, x + 16, 633, f"Altitude   {s['alt'][k]:,.0f} m", 21, INK, True)
                txt(
                    d,
                    x + 461,
                    633,
                    clock(k) if finished else f"{s['speed'][k]:.1f} m/s airspeed",
                    19,
                    GRAY,
                    True,
                    "rm",
                )
                yy = 779 - 102 * s["alt"][: k + 1] / top
            xx = x + 64 + np.arange(k - offset + 1) * 399 / duration
            if k > offset:
                d.line(list(zip(xx, yy)), COL[j], 3)
            u, v = xx[-1], yy[-1]
            d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=COL[j])
        return pic

    return draw, duration


def choose(df):
    cases = {}
    for pilot in ("completion", "cruise"):
        grp = df[df.agent == pilot]
        o, f, h = [grp[grp.arm == arm].set_index("seed") for arm in ARMS]
        for title, mask in [
            ("shared", o.finish & f.finish & h.finish),
            ("gain", (1 - o.finish) & f.finish),
            ("loss", o.finish & (1 - f.finish)),
        ]:
            keys = o.index[mask.astype(bool)]
            if not len(keys):
                continue
            values = o.seconds.loc[keys] if title != "gain" else f.seconds.loc[keys]
            seed = int((values - values.median()).abs().sort_index().idxmin())
            cases[pilot + "-" + title] = seed
    return cases


def main():
    df = pd.read_csv(REPORT / "flights.csv")
    cases = choose(df)
    (REPORT / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    for name, seed in cases.items():
        pilot = name.split("-")[0]
        tracks = [load(seed, pilot, arm) for arm in ARMS]
        for data in tracks:
            data["row"].update(
                finish=data["row"]["outcome"] == "finished",
                landout=data["row"]["outcome"] == "landed_out",
            )
        views = [(name, False, 0)]
        if name.endswith("shared"):
            views.append((pilot + "-bank", True, 0))
            # Center the most productive 120 s of the filtered flight inside the common clock.
            stop = int(min(f["row"]["seconds"] for f in tracks))
            s = tracks[1]["s"]
            energy = s["alt"] + s["speed"] ** 2 / (2 * 9.81)
            offset = int(np.argmax(energy[120 : stop + 1] - energy[: stop - 119]))
            if offset > 0:
                views.append((pilot + "-climb", True, offset))
        for stem, detail, offset in views:
            draw, duration = scene(tracks, detail, offset)
            draw(duration).save(REPORT / (stem + ".png"))
            print(stem, seed, offset, duration, flush=True)
            if not detail and not name.endswith("shared"):
                continue
            with iio.get_writer(
                REPORT / (stem + ".mp4"),
                fps=12,
                codec="libx264",
                quality=8,
                ffmpeg_params=["-movflags", "+faststart", "-threads", "4"],
            ) as writer:
                for t in np.linspace(0, duration, 361).round().astype(int):
                    img = np.asarray(draw(int(t)))
                    writer.append_data(img)
                for _ in range(24):
                    writer.append_data(img)


if __name__ == "__main__":
    main()
