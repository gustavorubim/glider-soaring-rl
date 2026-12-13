"""Render paired replays from qualification and matched unmarked core tests."""

import argparse
import json

import imageio.v2 as iio
import numpy as np
import pandas as pd
from flight_train import OUT, REPORT, SEEDS
from phase_analysis import reconstruct
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, load, plane, scene, txt


def median_start(values):
    return int((values - values.median()).abs().sort_index().idxmin())


def movie(name, draw, length, n):
    draw(length).save(REPORT / f"{name}.png")
    with iio.get_writer(
        REPORT / f"{name}.mp4",
        fps=12,
        codec="libx264",
        quality=8,
        ffmpeg_params=["-movflags", "+faststart", "-threads", "3"],
    ) as writer:
        for t in np.linspace(0, length, n + 1).round().astype(int):
            pixels = np.asarray(draw(int(t)))
            writer.append_data(pixels)
        for _ in range(24):
            writer.append_data(pixels)


def thermal():
    df = pd.read_csv(REPORT / "tracking.csv")
    group = df[(df.arm == "tracker") & (df.radius == 100)].set_index("seed")
    seed = median_start(group.energy120)
    cases = [
        ("completion", "original"),
        (f"{SEEDS[0]}-adaptive", "adaptive"),
        ("completion", "tracker"),
    ]
    labels = ["Original", "Adaptive retrained", "Lift tracker"]
    offset = group.loc[seed, "offset"]
    maps = []
    pic = Image.new("RGB", (1536, 928), PAPER)
    d = ImageDraw.Draw(pic)
    txt(d, 32, 32, f"SINGLE THERMAL     /     100 m RADIUS     /     SEED {seed}", 18, GRAY, True)
    txt(d, 30, 82, "Can the pilot stay in narrow lift?", 40, INK, True)
    txt(d, 1502, 32, "ELAPSED", 17, GRAY, True, "rm")
    for j, (agent, arm) in enumerate(cases):
        with np.load(OUT / "tracking" / f"{seed}-100-{agent}-{arm}.npz") as data:
            x = np.r_[-offset, data["x"] - data["drift_x"] - offset][:121]
            y = np.r_[-250, data["y"] - data["drift_y"] - 250][:121]
            h = np.r_[0.0, data["heading"]][:121]
            energy = np.r_[0.0, data["alt"] - 800 + (data["speed"] ** 2 - 625) / 19.62][:121]
            record = (
                group.loc[seed]
                if arm == "tracker"
                else df[
                    (df.arm == arm) & (df.agent == agent) & (df.radius == 100) & (df.seed == seed)
                ].iloc[0]
            )
            assert np.isclose(record.energy120, energy[-1])
            maps.append((x, y, h, energy))
    span = 335
    high = max(50, np.ceil(max(m[3].max() for m in maps) / 50) * 50)
    low = min(-50, np.floor(min(m[3].min() for m in maps) / 50) * 50)
    scale = 213 / span

    def vertical(v):
        return 791 - 130 * (v - low) / (high - low)

    for j, label in enumerate(labels):
        x = 22 + 500 * j
        d.rounded_rectangle((x, 130, x + 490, 844), 14, "white")
        txt(d, x + 19, 160, label, 27, COL[j], True)
        d.line((x + 18, 188, x + 472, 188), LIGHT, 2)
        for radius, color in [(100, "#dfefe8"), (60, "#bee2ce"), (30, "#8acead")]:
            r = radius * scale
            d.ellipse((x + 245 - r, 405 - r, x + 245 + r, 405 + r), color)
        d.line((x + 25, 595, x + 25 + 100 * scale, 595), INK, 3)
        txt(d, x + 25, 578, "100 m", 16)
        for v in [high, 0, low]:
            txt(d, x + 58, vertical(v), int(v), 16, GRAY, False, "rm")
            d.line((x + 66, vertical(v), x + 462, vertical(v)), LIGHT, 2)
        for sec in [0, 60, 120]:
            txt(d, x + 66 + 3.3 * sec, 815, f"{sec} s", 16, GRAY, False, "mm")
    txt(
        d,
        31,
        879,
        "Thermal-relative paths at a common scale. Dark green shows the inner 30 m. Energy includes altitude and airspeed.",
        21,
        GRAY,
    )

    def draw(t):
        frame = pic.copy()
        pen = ImageDraw.Draw(frame)
        txt(pen, 1503, 81, f"{t} s", 37, INK, True, "rm")
        for j, (u, v, h, energy) in enumerate(maps):
            x = 22 + 500 * j
            coords = list(zip(x + 245 + scale * u[: t + 1], 405 - scale * v[: t + 1], strict=True))
            if t:
                for a, b in zip(coords, coords[1:]):
                    if all(abs(p[0] - x - 245) < 209 and abs(p[1] - 405) < 191 for p in [a, b]):
                        pen.line([a, b], COL[j], 3)
                pen.line(
                    [(x + 66 + 3.3 * i, vertical(val)) for i, val in enumerate(energy[: t + 1])],
                    COL[j],
                    4,
                )
            if abs(scale * u[t]) < 209 and abs(scale * v[t]) < 191:
                plane(pen, *coords[-1], h[t], COL[j])
            else:
                txt(
                    pen,
                    x + 458,
                    575,
                    f"Off map  ·  {np.hypot(u[t], v[t]):.0f} m from center",
                    17,
                    COL[j],
                    True,
                    "rm",
                )
            txt(pen, x + 20, 625, "Energy change", 20, GRAY, True)
            txt(pen, x + 463, 625, f"{energy[t]:+.0f} m", 25, COL[j], True, "rm")
        return frame

    movie("encounter", draw, 120, 240)
    (REPORT / "encounter.json").write_text(
        json.dumps(dict(seed=seed, cases=cases, seconds=120, radius=100), indent=2)
    )


def course():
    df = pd.read_csv(REPORT / "flights.csv")
    cases = [
        ("completion", "original"),
        (f"{SEEDS[0]}-original", "original"),
        (f"{SEEDS[0]}-adaptive", "adaptive"),
    ]
    labels = ["Original", "Standard retrained", "Adaptive retrained"]
    o, f, a = [df[(df.agent == name) & (df.arm == arm)].set_index("seed") for name, arm in cases]
    shared = (o.finish * f.finish * a.finish == 1) & (o.n_points >= 4) & (o.family != "easy")
    selections = {
        "circuit": o.seconds[shared],
        "gain": a.seconds[(a.finish == 1) & (o.finish == 0)],
        "loss": o.seconds[(a.finish == 0) & (o.finish == 1)],
    }
    results = {}
    for key, values in selections.items():
        if values.empty:
            continue
        seed = median_start(values)
        panel = o.loc[seed, "panel"]
        tracks = [load(seed, name, arm, OUT / panel, REPORT) for name, arm in cases]
        for t in tracks:
            r = t["row"]
            r.update(finish=r["outcome"] == "finished", landout=r["outcome"] == "landed_out")
        with np.load(OUT / panel / f"{seed}-{cases[2][0]}-adaptive.npz") as z:
            tracks[2]["modes"] = reconstruct(
                dict(zip(z["fields"], z["trace"].T, strict=True)), z["initial"]
            )
        draw, length = scene(tracks, labels=labels)
        results[key] = dict(seed=seed, panel=panel, cases=cases, seconds=length)
        if key == "circuit":
            movie(key, draw, length, 360)
        else:
            draw(length).save(REPORT / f"{key}.png")
    (REPORT / "cases.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("view", choices=["course", "thermal"])
    if p.parse_args().view == "thermal":
        thermal()
    else:
        course()
