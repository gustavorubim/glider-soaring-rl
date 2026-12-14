"""Audited examples selected by matched outcomes, with synchronized simulated time."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from autonomous_replays import clock
from PIL import Image, ImageDraw
from reserve_eval import ALT, BANK, fly, launches, signals
from reserve_train import REPORT, digest, study
from roll_replays import plane, txt
from thermal_eval import HEADING
from thermal_visuals import BG, FAINT, GREY, INK, WHITE, coords, course, dot, extent, line

NAMES = {
    "baseline": "Frozen baseline",
    "practice": "Extra practice",
    "mixed": "Mixed tasks",
    "staged": "Staged curriculum",
    "weak": "Weak-lift cost",
    "reserve": "Altitude buffer",
    "joint": "Both rewards",
}
BLUE = "#2e5399"
TEAL = "#007664"
RUST = "#b84716"


def chart():
    table = pd.read_csv(REPORT / "overall.csv").set_index("arm")
    runs = pd.read_csv(REPORT / "per-seed.csv")
    pic = Image.new("RGB", (1410, 763), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1410, 98), INK)
    txt(d, 30, 34, "Cross-country performance and altitude management", 32, WHITE, True)
    txt(
        d,
        31,
        74,
        "120 matched tasks   /   60 changing and 60 shifted   /   3 training seeds per recipe   /   one frozen reference",
        19,
        "#cbe7eb",
    )
    for x, name, detail in [
        (32, "Pilot", ""),
        (281, "Finishes", "out of 120"),
        (640, "Reserve", "out of 120"),
        (793, "Below 300 m", "s / flight"),
        (980, "Weak turns", "s / flight hour"),
        (1180, "Prompt exit", "eligible groups"),
    ]:
        txt(d, x, 135, name, 21, INK, True)
        txt(d, x, 163, detail, 17, GREY)
    left, right = 281, 531
    lo = runs.finishes.min() - 2
    hi = runs.finishes.max() + 2

    def xp(v):
        return left + (v - lo) / (hi - lo) * (right - left)

    ref = xp(table.loc["baseline"].finishes)
    for j, (arm, name) in enumerate(NAMES.items()):
        y = 209 + 58 * j
        d.rectangle((16, y - 26, 1392, y + 26), WHITE)
        color = BLUE if arm == "baseline" else TEAL if j >= 4 else GREY
        txt(d, 32, y, name, 20, color, True)
        g = table.loc[arm]
        vals = runs[runs.arm == arm].finishes.to_numpy()
        d.line((left, y, right, y), FAINT, 2)
        d.line((ref, y - 24, ref, y + 24), "#9cb0ce", 2)
        d.line((xp(vals.min()), y, xp(vals.max()), y), color, 3)
        for k, v in enumerate(vals):
            dot(d, (xp(v), y + (k - (len(vals) - 1) / 2) * 8), color, 6)
        txt(d, 551, y, f"{vals.mean():.1f}", 20, color, True)
        for x, value in [(640, g.reserve * 120 / g.starts), (793, g.low_s), (980, g.high_weak_s_h)]:
            txt(d, x, y, f"{value:.1f}", 20, INK)
        txt(d, 1180, y, f"{g.prompt_pct:.1f}%", 20, INK, True)
        txt(d, 1263, y, f"({int(g.eligible):,})", 16, GREY)
    txt(d, left, 604, str(lo), 15, GREY)
    txt(d, right, 604, str(hi), 15, GREY, False, "rm")
    txt(
        d,
        32,
        641,
        "Dots show individual training seeds. The vertical line marks the baseline. Finish counts are averages.",
        18,
        INK,
        True,
    )
    txt(
        d,
        32,
        676,
        "Reserve counts finishes that stayed at or above 300 m. All starts count toward average time below 300 m.",
        18,
        GREY,
    )
    txt(
        d,
        32,
        707,
        "Weak turns use a 30-second net climb below 0.55 m/s at 900 m or higher. Prompt exits end the turn group within 30 seconds.",
        18,
        GREY,
    )
    txt(
        d,
        32,
        736,
        "Different trajectories expose pilots to different lift. These rates describe behavior along the paths they chose.",
        17,
        GREY,
    )
    pic.save(REPORT / "scores.png")


def select(df, choice, kind):
    first = "baseline" if kind in ("shifted", "joint") else "staged"
    second = choice["nominee"] if kind == "shifted" else kind
    seeds = {"baseline": 0, **choice["representatives"]}

    def get(arm):
        return df[(df.arm == arm) & (df.train_seed == seeds[arm])].set_index("seed")

    a, b = get(first), get(second)
    if kind == "weak":
        options = a[a.finish.eq(1) & b.finish.eq(1) & a.eligible.gt(0)]
        key = "weak_high_s"
    elif kind == "joint":
        options = a[a.panel.eq("shifted") & a.finish.eq(1) & b.finish.eq(1)]
        key = "seconds"
    elif kind == "reserve":
        options = a[a.panel.eq("shifted") & a.safe.ne(b.safe)]
        if options.empty:
            options = a[a.panel.eq("shifted") & (a.dipped.eq(1) | b.dipped.eq(1))]
        key = "km"
    else:
        options = a[a.panel.eq("shifted") & a.finish.ne(b.finish)]
        if options.empty:
            options = a[a.panel.eq("shifted")]
        key = "km"
    score = (options[key] - options[key].median()).abs()
    seed = int(score.sort_index().idxmin())
    return [dict(seed=seed, **frame.loc[seed].to_dict()) for frame in (a, b)]


def replay(row):
    case = next(c for c in launches("test") if c[3] == row["seed"])
    check, log, wp = fly(row["arm"], row["train_seed"], case)
    for k, v in row.items():
        if isinstance(v, float):
            np.testing.assert_allclose(check[k], v, atol=1e-8, rtol=1e-9)
        else:
            assert check[k] == v, (k, check[k], v)
    return log, wp


def render(rows, logs, wp, kind):
    maps = {}
    bounds = extent(logs, wp)
    end = max(len(z) - 1 for z in logs.values())
    top = max(z[:, ALT].max() for z in logs.values())
    first = rows[0]
    image = Image.new("RGB", (1120, 716), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 1120, 82), INK)
    title = {
        "weak": "Weak lift at altitude",
        "reserve": "Managing the altitude buffer",
        "joint": "Both rewards in shifted weather",
        "shifted": "A difficult-weather comparison",
    }[kind]
    txt(d, 25, 26, title, 25, WHITE, True)
    txt(
        d,
        25,
        59,
        f"{first['km']:.1f} km    /    {first['panel']} weather    /    {first['condition']}    /    seed {first['seed']}",
        17,
        "#cbe7eb",
    )
    alerts = {}
    for j, row in enumerate(rows):
        x = 15 + j * 552
        z = logs[row["arm"]]
        d.rectangle((x, 96, x + 537, 654), WHITE)
        txt(d, x + 14, 122, NAMES[row["arm"]], 22, [BLUE, TEAL][j], True)
        box = x + 12, 148, 513, 295
        course(d, box, wp, bounds)
        xy = coords(z[:, :2], box, *bounds)[0]
        curve = np.c_[x + 13 + 510 * np.arange(len(z)) / end, 615 - 89 * z[:, ALT] / top].astype(
            int
        )
        maps[j] = xy, curve
        alerts[j] = signals(z) & (z[:, ALT] >= 900)
        y = 615 - 89 * 300 / top
        d.rectangle((x + 13, y, x + 523, 615), "#fff0e9")
        d.line((x + 13, y, x + 523, y), RUST, 1)
        txt(d, x + 14, 635, "0 min", 14, GREY)
        txt(d, x + 523, 635, f"{end / 60:.1f} min", 14, GREY, False, "rm")
    txt(
        d,
        20,
        681,
        "Altitude AGL    /    orange trace marks weak turns at or above 900 m    /    shaded band below 300 m    /    north up",
        17,
        INK,
    )

    def frame(t):
        canvas = image.copy()
        pen = ImageDraw.Draw(canvas)
        txt(pen, 1090, 37, clock(t), 28, WHITE, True, "rm")
        for j, row in enumerate(rows):
            x = 15 + j * 552
            color = [BLUE, TEAL][j]
            z = logs[row["arm"]]
            i = min(len(z) - 1, t)
            xy, curve = maps[j]
            label = (
                row["outcome"].replace("_", " ").capitalize() + "  " + clock(i)
                if i == len(z) - 1
                else ("Weak turn" if alerts[j][i] else "On course")
            )
            txt(pen, x + 520, 123, label, 17, INK, True, "rm")
            line(pen, xy[: i + 1], color, 3)
            plane(pen, *xy[i], z[i, HEADING], color)
            line(pen, curve[: i + 1], color, 2)
            edges = np.flatnonzero(np.diff(np.r_[False, alerts[j][: i + 1], False]))
            for start, stop in edges.reshape(-1, 2):
                line(pen, curve[max(0, start - 1) : stop], RUST, 3)
            dot(pen, curve[i], color, 5)
            for k, (caption, val) in enumerate(
                [
                    ("Altitude", f"{z[i, ALT]:.0f} m"),
                    ("Bank", f"{np.degrees(z[i, BANK]):+.0f}°"),
                    ("Weak turns", f"{alerts[j][: i + 1].sum():.0f} s"),
                    ("Below 300 m", f"{(z[1 : i + 1, ALT] < 300).sum():.0f} s"),
                ]
            ):
                xx = x + 15 + 130 * k
                txt(pen, xx, 463, caption, 16, GREY)
                txt(pen, xx, 491, val, 20, INK, True)
        return canvas

    ticks = np.unique(
        np.r_[np.linspace(0, end, 220, dtype=int), [len(z) - 1 for z in logs.values()]]
    )
    frame(end).save(REPORT / f"{kind}.png")
    frames = (frame(i).quantize(colors=128, dither=Image.Dither.NONE) for i in ticks)
    target = REPORT / f"{kind}.gif"
    next(frames).save(
        target,
        save_all=True,
        append_images=frames,
        loop=0,
        disposal=1,
        duration=[550] + [85] * (len(ticks) - 2) + [2400],
    )
    with Image.open(target) as gif:
        assert gif.n_frames == len(ticks)
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--examples",
        nargs="+",
        choices=("weak", "reserve", "shifted", "joint"),
        default=["weak", "reserve", "shifted", "joint"],
    )
    args = p.parse_args()
    df = pd.read_csv(REPORT / "test.csv")
    choice = json.loads((REPORT / "selection.json").read_text())
    chart()
    for kind in args.examples:
        rows = select(df, choice, kind)
        file = REPORT / f"{kind}.npz"
        case = REPORT / f"{kind}.json"
        if args.replay:
            with ProcessPoolExecutor(max_workers=2, initializer=study.B.one_thread) as pool:
                results = list(pool.map(replay, rows))
            logs = {r["arm"]: z for r, (z, _) in zip(rows, results, strict=True)}
            wp = results[0][1]
            np.testing.assert_array_equal(wp, results[1][1])
            np.savez_compressed(file, waypoints=wp, **logs)
            case.write_text(
                json.dumps(
                    dict(
                        rows=rows,
                        sha256=digest(file),
                        fields=[
                            "x",
                            "y",
                            "alt",
                            "tas",
                            "bank",
                            "yaw_rate",
                            "lift",
                            "remaining",
                            "heading",
                        ],
                    ),
                    indent=2,
                )
                + "\n"
            )
        else:
            saved = json.loads(case.read_text())
            assert saved["sha256"] == digest(file) and saved["rows"] == rows
            with np.load(file) as archive:
                logs = {r["arm"]: archive[r["arm"]] for r in rows}
                wp = archive["waypoints"]
        render(rows, logs, wp, kind)


if __name__ == "__main__":
    main()
