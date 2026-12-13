"""Aligned replays for held-out starts plus the paired control scorecard."""

import json

import imageio.v2 as iio
import numpy as np
import pandas as pd
from phase_analysis import reconstruct
from phase_study import ARMS, OUT, REPORT
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, load, scene, txt

LABEL = ["Original", "Fixed filter", "Adaptive"]


def scorecard():
    df = pd.read_csv(REPORT / "summary.csv")
    sweep = pd.read_csv(REPORT / "radius-sweep.csv")
    assert (
        len(sweep) == 1200 and sweep.groupby(["radius", "seed"]).fingerprint.nunique().eq(1).all()
    )
    assert sweep.groupby(["agent", "arm", "radius"]).size().eq(40).all()
    pic = Image.new("RGB", (1536, 1070), PAPER)
    d = ImageDraw.Draw(pic)
    txt(d, 48, 38, "CROSS-COUNTRY SOARING     /     HELD-OUT FLIGHTS", 19, GRAY, True)
    txt(d, 1487, 38, "2 PILOTS     •     3 CONTROLS     •     720 FLIGHTS", 19, GRAY, True, "rm")
    txt(d, 46, 98, "Task completion and control smoothness", 43, INK, True)
    columns = [
        (419, "Finishes", "of 120 starts", "finished", 120),
        (695, "Reserve finishes", "always ≥300 m", "reserve", 120),
        (985, "Bank travel", "degrees / second", "roll_deg_s", 15),
        (1250, "Rapid reversals", "events / minute", "reversals_min", 15),
    ]
    for x, title, unit, _, _ in columns:
        txt(d, x, 165, title, 23, INK, True)
        txt(d, x, 197, unit, 18, GRAY)
    for j, pilot in enumerate(["completion", "cruise"]):
        y = 222 + j * 185
        d.rounded_rectangle((30, y, 1506, y + 172), 13, "white")
        txt(d, 49, y + 34, pilot.title(), 23, INK, True)
        for i, arm in enumerate(ARMS):
            row = df[(df.agent == pilot) & (df.arm == arm) & (df.panel == "fresh")].iloc[0]
            cy = y + 34 + 51 * i
            txt(d, 214, cy, LABEL[i], 22, COL[i], True)
            for x, _, _, key, limit in columns:
                val = row[key]
                d.rectangle((x, cy - 8, x + 163, cy + 8), LIGHT)
                if val > 0:
                    d.rectangle((x, cy - 8, x + 163 * val / limit, cy + 8), COL[i])
                txt(d, x + 176, cy, int(val) if limit > 20 else f"{val:.1f}", 22, INK, True)
    txt(d, 47, 628, "Isolated thermals captured in 40 approaches per radius", 29, INK, True)
    txt(d, 1485, 626, "Separate 180-second drills", 19, GRAY, False, "rm")
    for j, pilot in enumerate(["completion", "cruise"]):
        x = 30 + j * 750
        d.rounded_rectangle((x, 675, x + 726, 949), 13, "white")
        txt(d, x + 21, 711, pilot.title(), 23, INK, True)
        for k, radius in enumerate([100, 120, 140, 160, 180]):
            cx = x + 206 + k * 111
            txt(d, cx, 711, f"{radius} m", 19, GRAY, True, "mm")
            for i, arm in enumerate(ARMS):
                cy = 771 + 60 * i
                if not k:
                    txt(d, x + 21, cy, LABEL[i], 20, COL[i], True)
                v = int(
                    sweep[
                        (sweep.agent == pilot) & (sweep.arm == arm) & (sweep.radius == radius)
                    ].capture.sum()
                )
                d.rectangle((cx - 39, cy + 14, cx + 39, cy + 20), LIGHT)
                if v:
                    d.rectangle((cx - 39, cy + 14, cx - 39 + 78 * v / 40, cy + 20), COL[i])
                txt(d, cx, cy - 3, v, 21, INK, True, "mm")
    txt(
        d,
        45,
        985,
        "Flight rates use one vote per start during policy control. Each pilot faced 60 changing and 60 shifted skies with every controller.",
        19,
        GRAY,
    )
    txt(
        d,
        45,
        1024,
        "Capture requires 30 m of energy gain and at least 270° of net turning in the preceding 30 s before the thermal disappears at 120 s.",
        19,
        GRAY,
    )
    pic.save(REPORT / "scorecard.png")


def median_seed(values):
    return int((values - values.median()).abs().sort_index().idxmin())


def select_cases(fresh):
    # Prefer one challenging, common route for both pilots. Avoid selection by treatment effect size.
    overall = fresh.groupby("seed").agg(
        done=("finish", "sum"), points=("n_points", "first"), family=("family", "first")
    )
    common = overall.index[(overall.done == 6) & (overall.points >= 4) & (overall.family != "easy")]
    chosen = {}
    for pilot, g in fresh.groupby("agent"):
        o, f, a = [g[g.arm == arm].set_index("seed") for arm in ARMS]
        keys = common
        if not len(keys):
            keys = o.index[(o.finish * f.finish * a.finish == 1) & (o.n_points >= 4)]
        if not len(keys):
            keys = o.index[(o.finish * f.finish * a.finish) == 1]
        if len(keys):
            values = (
                fresh[fresh.arm == "original"].groupby("seed").seconds.mean()
                if len(common)
                else o.seconds
            )
            chosen[pilot + "-shared"] = median_seed(values.loc[keys])
        for name, mask, s in [
            ("gain", (o.finish == 0) & (a.finish == 1), a),
            ("loss", (o.finish == 1) & (a.finish == 0), o),
        ]:
            if mask.any():
                chosen[pilot + "-" + name] = median_seed(s.loc[mask, "seconds"])
    return chosen


def render(name, seed, panel):
    pilot = name.split("-")[0]
    tracks = [load(seed, pilot, arm, OUT / panel, REPORT) for arm in ARMS]
    for data in tracks:
        r = data["row"]
        r.update(finish=r["outcome"] == "finished", landout=r["outcome"] == "landed_out")
    with np.load(OUT / panel / f"{seed}-{pilot}-adaptive.npz") as z:
        tracks[2]["modes"] = reconstruct(
            dict(zip(z["fields"], z["trace"].T, strict=True)), z["initial"]
        )
    views = [(name, False, 0, None)]
    if name.endswith("shared"):
        stop = int(min(t["row"]["seconds"] for t in tracks))
        # Pick the highest total energy gain across all three, without targeting a winner.
        gains = []
        for t in tracks:
            s = t["s"]
            height = s["alt"] + s["speed"] ** 2 / (2 * 9.81)
            gains.append(height[120 : stop + 1] - height[: stop - 119])
        offset = int(np.argmax(np.sum(gains, axis=0)))
        views.extend(
            [
                (pilot + "-bank", True, 0, None),
                (pilot + "-climb", True, offset, "Two minutes of thermal flying"),
            ]
        )
    clips = {}
    for stem, detail, start, title in views:
        draw, length = scene(tracks, detail, start, labels=LABEL, detail_title=title)
        draw(length).save(REPORT / f"{stem}.png")
        clips[stem] = [start, start + length]
        print(stem, seed, start, length, flush=True)
        if not name.endswith("shared"):
            continue
        with iio.get_writer(
            REPORT / f"{stem}.mp4",
            fps=12,
            codec="libx264",
            quality=8,
            ffmpeg_params=["-movflags", "+faststart", "-threads", "5"],
        ) as out:
            for second in np.linspace(0, length, 361).round().astype(int):
                image = np.asarray(draw(int(second)))
                out.append_data(image)
            for _ in range(24):
                out.append_data(image)
    return dict(seed=seed, panel=panel, windows=clips)


def main():
    scorecard()
    df = pd.read_csv(REPORT / "flights.csv")
    fresh = df[df.panel != "development"]
    cases = select_cases(fresh)
    records = {}
    for name, seed in cases.items():
        panel = fresh[fresh.seed == seed].panel.iloc[0]
        records[name] = render(name, seed, panel)
    (REPORT / "cases.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
