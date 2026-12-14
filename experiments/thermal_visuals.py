"""Render aligned autonomous pilot comparisons from verified 1 Hz replays."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from autonomous_replays import clock
from PIL import Image, ImageDraw
from roll_replays import dashed, plane, txt
from thermal_eval import ALT, BANK, HEADING, LIFT, TAS, circle_runs, fly, launches
from thermal_skills import REPORT, digest, study

INK = "#132f45"
GREY = "#476278"
FAINT = "#dae6ec"
BG = "#edf3f6"
WHITE = "#ffffff"
BLUE = "#2855a4"
GOLD = "#ad5108"
LABELS = dict(
    baseline="Autonomous baseline",
    practice="Extra practice",
    acquire="Acquisition",
    center="Centering",
    depart="Departure",
    combined="Combined",
)
COLORS = dict(
    baseline=BLUE,
    practice="#60687d",
    acquire="#97458b",
    center="#087987",
    depart="#a74a16",
    combined="#387031",
)


def choose(df, pick, challenge=False):
    seeds = {"baseline": 0, **pick["representatives"]}
    rows = df[df.train_seed == df.arm.map(seeds)].copy()
    assert rows.groupby("seed").size().eq(6).all()
    if challenge:
        rows = rows[(rows.panel == "shifted") & (rows.n_points >= 5)]
        split = (rows.groupby("seed").finish.sum() - 3).abs()
        rows = rows[rows.seed.isin(split[split == split.min()].index)]
        distance = rows[rows.arm == "baseline"].km.median()
        seed = rows.assign(err=(rows.km - distance).abs()).sort_values(["err", "seed"]).iloc[0].seed
        return rows[rows.seed == seed].set_index("arm").loc[list(LABELS)].reset_index()
    shared = rows.groupby("seed").finish.sum()
    eligible = rows[(rows.arm == "baseline") & rows.seed.isin(shared[shared == shared.max()].index)]
    seed = int(
        eligible.assign(err=(eligible.seconds - eligible.seconds.median()).abs())
        .sort_values(["err", "seed"])
        .iloc[0]
        .seed
    )
    return rows[rows.seed == seed].set_index("arm").loc[list(LABELS)].reset_index()


def replay(row):
    case = next(c for c in launches("test") if c[3] == row["seed"])
    result, log, wp = fly(row["arm"], row["train_seed"], case)
    for k, v in row.items():
        if isinstance(v, float):
            np.testing.assert_allclose(result[k], v, rtol=1e-9, atol=1e-8)
        else:
            assert result[k] == v, (k, result[k], v)
    return log, wp


def coords(xy, box, lo, hi):
    x, y, w, h = box
    scale = min((w - 24) / max(1, hi[0] - lo[0]), (h - 24) / max(1, hi[1] - lo[1]))
    return ((xy - (lo + hi) / 2) * [scale, -scale] + [x + w / 2, y + h / 2]).round().astype(
        int
    ), scale


def line(d, points, color, width=2):
    if len(points) > 1:
        d.line(list(map(tuple, points.tolist())), color, width, joint="curve")


def dot(d, pos, color, r=5):
    x, y = pos
    d.ellipse((x - r, y - r, x + r, y + r), color, WHITE, 1)


def extent(logs, wp):
    world = np.concatenate(
        [wp[:, :2] - wp[:, 2:], wp[:, :2] + wp[:, 2:], *[z[:, :2] for z in logs.values()]]
    )
    return world.min(axis=0), world.max(axis=0)


def course(d, box, wp, bounds):
    x, y, w, h = box
    d.rectangle((x, y, x + w, y + h), "#f5f9fb")
    marks, scale = coords(wp[:, :2], box, *bounds)
    for a, b in zip(marks, marks[1:]):
        dashed(d, a, b)
    xx, yy = marks[-1]
    r = wp[-1, 2] * scale
    d.ellipse((xx - r, yy - r, xx + r, yy + r), outline=GOLD, width=1)
    for xy in marks[:-1]:
        dot(d, xy, INK, 5)


def summary_chart():
    per = pd.read_csv(REPORT / "per-seed.csv")
    g = pd.read_csv(REPORT / "overall.csv").set_index("arm")
    im = Image.new("RGB", (1350, 676), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1350, 95), INK)
    txt(d, 32, 34, "Do extra thermal cues improve the flight?", 31, WHITE, True)
    txt(
        d,
        33,
        72,
        "120 matched launches    /    60 changing + 60 shifted    /    3 training seeds per continuation",
        18,
        "#c5e7e7",
    )
    columns = [
        (32, "Pilot", ""),
        (273, "Tasks finished", "out of 120 per seed"),
        (685, "Reserve", "finishes / 120"),
        (865, "Capture", "low encounters"),
        (1030, "Centering", "energy m/s"),
        (1190, "Turn again", "within 60 s"),
    ]
    for x, title, unit in columns:
        txt(d, x, 133, title, 20, INK, True)
        txt(d, x, 161, unit, 16, GREY)
    left, right = 273, 582
    low = int(per.finishes.min()) - 3
    high = int(per.finishes.max()) + 3

    def px(v):
        return left + (v - low) / (high - low) * (right - left)

    ref = px(g.loc["baseline"].finishes)
    for j, (a, title) in enumerate(LABELS.items()):
        y = 204 + 60 * j
        r = g.loc[a]
        color = COLORS[a]
        d.rectangle((20, y - 26, 1330, y + 26), WHITE)
        txt(d, 32, y, title, 20, color, True)
        d.line((left, y, right, y), FAINT, 2)
        d.line((ref, y - 23, ref, y + 23), "#a5b7d5", 2)
        vals = per[per.arm == a].finishes.to_numpy()
        d.line((px(vals.min()), y, px(vals.max()), y), color, 3)
        for k, v in enumerate(vals):
            dot(d, (px(v), y + 8 * (k - (len(vals) - 1) / 2)), color, 6)
        txt(d, 605, y, f"{vals.mean():.1f}", 20, INK, True)
        txt(d, 686, y, f"{r.reserve * 120 / r.starts:.1f}", 20, INK)
        txt(d, 865, y, f"{r.capture_pct:.1f}%", 20, INK)
        txt(d, 1030, y, f"{r.energy_mps:.3f}", 20, INK)
        txt(d, 1190, y, f"{r.quick_pct:.1f}%", 20, INK)
    txt(d, left, 552, str(low), 15, GREY)
    txt(d, right, 552, str(high), 15, GREY, False, "rm")
    txt(
        d,
        32,
        589,
        "Dots show individual seeds. Counts are means. The vertical line marks the frozen pilot.",
        18,
        INK,
        True,
    )
    txt(
        d,
        32,
        620,
        "Reserve means at least 300 m AGL throughout a finish. Capture requires a sustained turn and energy gain.",
        17,
        GREY,
    )
    txt(
        d,
        32,
        648,
        "A new turn can be part of the same climb. Different paths give pilots different opportunities.",
        17,
        GREY,
    )
    im.save(REPORT / "results.png")


def strongest(log):
    energy = log[:, ALT] + log[:, TAS] ** 2 / 19.62
    return max(circle_runs(log), key=lambda ij: energy[ij[1]] - energy[ij[0]], default=(0, 0))


def gallery(rows, logs, wp, prefix):
    bounds = extent(logs, wp)
    first = rows.iloc[0]
    im = Image.new("RGB", (1500, 1060), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1500, 99), INK)
    txt(d, 32, 34, f"Six pilots on the same {first.km:.1f} km course", 32, WHITE, True)
    txt(
        d,
        33,
        73,
        f"{first.panel.capitalize()} weather    /    {first.condition}    /    flight seed {first.seed}    /    north up",
        19,
        "#c9e8e9",
    )
    top = max(z[:, ALT].max() for z in logs.values())
    end = max(len(z) - 1 for z in logs.values())
    for j, row in rows.iterrows():
        x, y = 20 + (j % 3) * 493, 116 + 430 * (j // 3)
        color = COLORS[row.arm]
        log = logs[row.arm]
        d.rectangle((x, y, x + 473, y + 412), WHITE)
        txt(d, x + 15, y + 27, LABELS[row.arm], 22, color, True)
        txt(d, x + 457, y + 27, clock(row.seconds), 20, INK, True, "rm")
        i, k = strongest(log)
        box = x + 14, y + 58, 263, 209
        course(d, box, wp, bounds)
        path, _ = coords(log[:, :2], box, *bounds)
        line(d, path, color)
        dot(d, path[k], GOLD, 6)
        close = log[max(0, i - 20) : k + 31, :2]
        b = x + 285, y + 58, 174, 209
        d.rectangle((b[0], b[1], b[0] + b[2], b[1] + b[3]), "#f7f5ef")
        detail, _ = coords(close, b, close.min(axis=0), close.max(axis=0))
        line(d, detail, GREY, 2)
        a = min(i, 20)
        line(d, detail[a : a + k - i + 1], color, 3)
        dot(d, detail[a], INK, 5)
        dot(d, detail[a + k - i], GOLD, 6)
        gain = log[k, ALT] - log[i, ALT]
        txt(d, x + 15, y + 288, f"{row.circle_s / 60:.1f} min circling", 17, GREY, True)
        txt(d, x + 457, y + 288, f"{gain:+.0f} m in {k - i} s", 17, GOLD, True, "rm")
        tx = x + 15 + np.arange(len(log)) / end * 442
        baseline = y + 371
        d.line((x + 15, baseline, x + 457, baseline), FAINT)
        d.line((x + 15, baseline - 300 / top * 62, x + 457, baseline - 300 / top * 62), "#dfb08c")
        line(d, np.c_[tx, baseline - log[:, ALT] / top * 62].astype(int), color)
        txt(d, x + 15, y + 391, f"Low point  {row.min_alt:.0f} m", 16, GREY)
        txt(d, x + 457, y + 391, row.outcome.replace("_", " ").capitalize(), 16, INK, True, "rm")
    txt(
        d,
        25,
        995,
        "Left  /  full track and dashed task      Right  /  strongest circling run, entry in navy and exit in gold      Below  /  altitude and 300 m reserve",
        18,
        INK,
        True,
    )
    txt(
        d,
        25,
        1030,
        "Course maps share a scale. Close-ups fit each turn. Altitude charts share the same time and height scales.",
        18,
        GREY,
    )
    im.save(REPORT / (prefix + "routes.png"))


def animation(rows, logs, wp, nominee, prefix):
    pair = ["baseline", nominee]
    subset = {k: logs[k] for k in pair}
    bounds = extent(subset, wp)
    top = max(z[:, ALT].max() for z in subset.values())
    end = max(len(z) - 1 for z in subset.values())
    base = Image.new("RGB", (1060, 640), BG)
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, 1060, 73), INK)
    txt(d, 22, 24, "Matched flight   /   autonomous PPO", 23, WHITE, True)
    txt(
        d,
        23,
        53,
        f"{rows.iloc[0].km:.1f} km    ·    seed {rows.iloc[0].seed}    ·    shared clock    ·    north up",
        16,
        "#c6e5e7",
    )
    paths = {}
    for j, name in enumerate(pair):
        x = 14 + 524 * j
        d.rectangle((x, 85, x + 507, 626), WHITE)
        txt(d, x + 15, 110, LABELS[name], 22, COLORS[name], True)
        box = x + 12, 134, 483, 300
        course(d, box, wp, bounds)
        paths[name] = coords(subset[name][:, :2], box, *bounds)[0]
        d.line((x + 12, 599 - 300 / top * 72, x + 495, 599 - 300 / top * 72), "#dfb08c", 1)
        txt(d, x + 12, 612, "Altitude above ground   /   orange line at 300 m", 14, GREY)

    def frame(t):
        im = base.copy()
        d = ImageDraw.Draw(im)
        txt(d, 1038, 36, clock(t), 28, WHITE, True, "rm")
        for j, name in enumerate(pair):
            log = subset[name]
            x = 14 + 524 * j
            color = COLORS[name]
            i = min(len(log) - 1, t)
            r = log[i]
            path = paths[name]
            line(d, path[: i + 1], color, 3)
            plane(d, *path[i], r[HEADING], color)
            outcome = rows[rows.arm == name].iloc[0].outcome.replace("_", " ").capitalize()
            state = f"{outcome}   {clock(i)}" if i == len(log) - 1 else "On course"
            txt(d, x + 490, 110, state, 16, GREY, True, "rm")
            for k, (label, value) in enumerate(
                [
                    ("Altitude", f"{r[ALT]:.0f} m"),
                    ("Bank", f"{np.degrees(r[BANK]):+.0f}°"),
                    ("Airspeed", f"{3.6 * r[TAS]:.0f} km/h"),
                    ("Sim. lift", f"{r[LIFT]:+.1f} m/s"),
                ]
            ):
                txt(d, x + 15 + 123 * k, 456, label, 15, GREY)
                txt(d, x + 15 + 123 * k, 483, value, 19, INK, True)
            p = np.c_[
                x + 12 + 483 * np.arange(i + 1) / end, 599 - 72 * log[: i + 1, ALT] / top
            ].astype(int)
            line(d, p, color)
            dot(d, p[-1], color)
        return im.quantize(colors=128, dither=Image.Dither.NONE)

    ticks = np.unique(
        np.r_[np.linspace(0, end, 220, dtype=int), [len(z) - 1 for z in subset.values()]]
    )
    frames = (frame(t) for t in ticks)
    file = REPORT / (prefix + "comparison.gif")
    next(frames).save(
        file,
        save_all=True,
        append_images=frames,
        loop=0,
        duration=[600] + [85] * (len(ticks) - 2) + [2300],
        disposal=1,
    )
    with Image.open(file) as im:
        assert im.n_frames == len(ticks)
        for i in range(im.n_frames):
            im.seek(i)
            im.load()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--replay", action="store_true", help="Regenerate traces from local study checkpoints"
    )
    args = parser.parse_args()
    selection = json.loads((REPORT / "selection.json").read_text())
    summary_chart()
    for prefix in ("", "shifted-"):
        render(args, selection, prefix)


def render(args, selection, prefix):
    rows = choose(pd.read_csv(REPORT / "test.csv"), selection, bool(prefix))
    file = REPORT / (prefix + "tracks.npz")
    if not file.exists() or args.replay:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=study.B.one_thread) as pool:
            results = list(pool.map(replay, rows.to_dict("records")))
        wp = results[0][1]
        for _, w in results:
            np.testing.assert_array_equal(w, wp)
        logs = {k: v[0] for k, v in zip(LABELS, results, strict=True)}
        np.savez_compressed(file, **logs, waypoints=wp, seed=rows.iloc[0].seed)
    else:
        assert json.loads((REPORT / (prefix + "cases.json")).read_text())[
            "tracks_sha256"
        ] == digest(file)
        with np.load(file) as saved:
            assert int(saved["seed"]) == rows.iloc[0].seed
            logs = {k: saved[k] for k in LABELS}
            wp = saved["waypoints"]
    gallery(rows, logs, wp, prefix)
    animation(rows, logs, wp, selection["nominee"], prefix)
    cases = dict(
        tracks_sha256=digest(file),
        fields=[
            "east_m",
            "north_m",
            "alt_m",
            "tas_mps",
            "bank_rad",
            "yaw_rad_s",
            "sim_lift_mps",
            "remaining_m",
            "heading_rad",
        ],
        rows=rows.to_dict("records"),
        climbs={k: strongest(z) for k, z in logs.items()},
    )
    (REPORT / (prefix + "cases.json")).write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
