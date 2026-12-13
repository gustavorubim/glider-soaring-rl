"""Synchronized course and thermal replays plus paired controller comparisons."""

import argparse
import json

import imageio.v2 as iio
import numpy as np
import pandas as pd
from energy_control import ARMS, MODES
from energy_replay import VERIFIED
from energy_study import REPORT
from flight_visuals import median_start
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, RED, load, scene, txt

NAMES = dict(
    zip(ARMS, ["Hybrid", "Departure", "Route plan", "Combined", "Cloud detour"], strict=True)
)


def record(stem, draw, length):
    draw(length).save(REPORT / f"{stem}.png")
    with iio.get_writer(
        REPORT / f"{stem}.mp4",
        fps=12,
        codec="libx264",
        quality=8,
        ffmpeg_params=["-movflags", "+faststart", "-threads", "3"],
    ) as movie:
        for sec in np.linspace(0, length, 361).round().astype(int):
            frame = np.asarray(draw(int(sec)))
            movie.append_data(frame)
        for _ in range(24):
            movie.append_data(frame)


def replay():
    stage = "confirmation"
    df = pd.read_csv(REPORT / stage / "flights.csv")
    h, leave, r, b, c = [df[df.arm == k].set_index("seed") for k in ARMS]
    shared = (
        (h.finish * r.finish * b.finish == 1)
        & (h.n_points >= 4)
        & (h.family != "easy")
        & (r.plan_seconds > 0)
    )
    if not shared.any():
        shared = (h.finish * r.finish * b.finish == 1) & (r.plan_seconds > 0)
    # A first release in both pilots at the same second, with a cue diversion on one.
    cue = (leave.first_mode == 3) & (leave.first_s == c.first_s) & (c.first_mode == 5)
    eligible = (
        cue
        & (leave.first_s > 40)
        & (
            pd.concat([h.seconds, leave.seconds, c.seconds], axis=1).min(axis=1)
            > leave.first_s + 90
        )
    )
    route = (h.finish * r.finish == 1) & (r.plan_seconds > 0)
    times = r.seconds - h.seconds
    cases = {}
    for name, values, arms in [
        ("course", h.seconds[shared], ["hybrid", "route", "both"]),
        ("release", leave.first_s[eligible], ["hybrid", "leave", "cloud"]),
        ("route-fast", times[route & (times < 0)], ["hybrid", "route", "both"]),
        ("route-slow", times[route & (times > 0)], ["hybrid", "route", "both"]),
        ("loss", h.seconds[(h.finish == 1) & (b.finish == 0)], ["hybrid", "route", "both"]),
        ("gain", b.seconds[(h.finish == 0) & (b.finish == 1)], ["hybrid", "route", "both"]),
    ]:
        if values.empty:
            continue
        seed = median_start(values)
        detail = name == "release"
        start = int(leave.loc[seed, "first_s"]) - 35 if detail else 0
        tracks = []
        for arm in arms:
            track = load(seed, "completion", arm, VERIFIED / stage, REPORT / stage)
            row = track["row"]
            row.update(finish=row["outcome"] == "finished", landout=row["outcome"] == "landed_out")
            if arm != "hybrid":
                with np.load(VERIFIED / stage / f"{seed}-completion-{arm}.npz") as z:
                    track["modes"] = np.array(MODES)[z["planning"][:, 0].astype(int)]
            tracks.append(track)
        draw, length = scene(
            tracks,
            detail,
            start,
            labels=[NAMES[k] for k in arms],
            detail_title="One climb, three departure decisions",
        )
        cases[name] = dict(
            panel=h.loc[seed, "panel"], seed=seed, arms=arms, start=start, end=start + length
        )
        if name in ("course", "release"):
            record(name, draw, length)
        else:
            draw(length).save(REPORT / f"{name}.png")
    (REPORT / "cases.json").write_text(json.dumps(cases, indent=2))
    print(cases)


def card():
    image = Image.new("RGB", (1536, 1032), PAPER)
    d = ImageDraw.Draw(image)
    txt(d, 42, 41, "THERMAL DEPARTURE    /    CROSS-COUNTRY PLANNING", 19, GRAY, True)
    txt(d, 42, 102, "Can we leave lift sooner and still finish?", 43, INK, True)
    txt(
        d,
        42,
        159,
        "Each pilot flew the same 120 starts per set. Time and circling changes use only courses both pilots finished.",
        23,
        GRAY,
    )
    for j, stage in enumerate(["development", "confirmation"]):
        s = pd.read_csv(REPORT / stage / "summary.csv").query("panel=='all'").set_index("arm")
        p = (
            pd.read_csv(REPORT / stage / "paired.csv")
            .query("panel=='all' and reference=='hybrid'")
            .set_index("arm")
        )
        y = 224 + 374 * j
        txt(d, 46, y, stage.title(), 27, INK, True)
        for x, label in [
            (354, "Finishes"),
            (604, "Reserve"),
            (854, "Flight time"),
            (1107, "Circling"),
            (1372, "Shared"),
        ]:
            txt(d, x, y, label, 22, GRAY, True)
        for i, arm in enumerate(ARMS):
            yy = y + 61 + 61 * i
            d.rounded_rectangle((31, yy - 28, 1504, yy + 28), 9, "white")
            color = [COL[0], "#734b93", COL[1], COL[2], "#526876"][i]
            txt(d, 51, yy, NAMES[arm], 24, color, True)
            for x, k in [(354, "finished"), (604, "reserve")]:
                val = int(s.loc[arm, k])
                d.rectangle((x, yy - 8, x + 161, yy + 8), LIGHT)
                d.rectangle((x, yy - 8, x + 161 * val / 120, yy + 8), color)
                txt(d, x + 178, yy, val, 22, INK, True)
            if arm == "hybrid":
                for x in [854, 1107, 1372]:
                    txt(d, x, yy, "—", 23, GRAY)
            else:
                for x, k, unit in [(854, "time_pct", "%"), (1107, "yaw35_min", " min")]:
                    val = p.loc[arm, k]
                    txt(d, x, yy, f"{val:+.1f}{unit}", 23, COL[1] if val < 0 else RED, True)
                txt(d, 1372, yy, int(p.loc[arm, "common"]), 23, INK, True)
    txt(
        d,
        46,
        966,
        "Reserve means at least 300 m throughout. Negative changes mean less time than Hybrid. Circling uses 35-second heading windows.",
        20,
        GRAY,
    )
    image.save(REPORT / "scorecard.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--card-only", action="store_true")
    args = p.parse_args()
    card()
    if not args.card_only:
        replay()
