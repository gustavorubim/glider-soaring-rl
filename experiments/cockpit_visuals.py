"""Figures for frozen pilots. Every displayed state is from a verified scored flight."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from autonomous_replays import clock
from cockpit import polar, speed
from cockpit_eval import fly, launches
from cockpit_train import REPORT, digest, study
from PIL import Image, ImageDraw
from roll_replays import plane, txt
from thermal_eval import ALT, HEADING, TAS
from thermal_visuals import BG, BLUE, FAINT, GREY, INK, WHITE, coords, course, dot, extent, line

NAMES = {
    "baseline": "Autonomous baseline",
    "practice": "Extra practice",
    "m0": "M0   Instruments",
    "m1": "M1   MC setting",
    "m2": "M2   Speed and glide",
    "m3": "M3   Climb history",
    "thermal": "T      Thermal assistant",
    "visual": "V      Full + cloud vision",
}
TEAL = "#00755e"
ORANGE = "#bc511c"
GOLD = "#aa6900"
PURPLE = "#784793"
COLORS = dict(
    zip(NAMES, [BLUE, GREY, "#626789", "#824e73", PURPLE, "#007c89", "#376957", TEAL], strict=True)
)


def scores():
    overall = pd.read_csv(REPORT / "overall.csv").set_index("arm")
    per = pd.read_csv(REPORT / "per-seed.csv")
    panels = pd.read_csv(REPORT / "panels.csv")
    pairs = pd.read_csv(REPORT / "pairs.csv")
    pic = Image.new("RGB", (1430, 848), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1430, 96), INK)
    txt(d, 26, 30, "How much does the cockpit help?", 31, WHITE, True)
    txt(
        d,
        27,
        70,
        "120 matched test courses   /   3 seeds per continuation   /   one frozen reference   /   no external steering",
        19,
        "#c5e0ea",
    )
    for x, a, b in [
        (25, "Pilot", ""),
        (317, "Completed", "per 120"),
        (654, "Reserve", "per 120"),
        (793, "Changing", "per 60"),
        (956, "Shifted", "per 60"),
        (1092, "Cost", "lower wins"),
        (1244, "Time", "joint finishes"),
    ]:
        txt(d, x, 129, a, 21, INK, True)
        txt(d, x, 154, b, 16, GREY)
    lo = per.finishes.min() - 2
    hi = per.finishes.max() + 2

    def xp(x):
        return 315 + 225 * (x - lo) / (hi - lo)

    ref = xp(overall.loc["baseline"].finishes)
    for j, (arm, name) in enumerate(NAMES.items()):
        y = 204 + j * 59 + 10 * (j >= 2) + 10 * (j >= 7)
        color = COLORS[arm]
        d.rectangle((12, y - 26, 1417, y + 26), "#dff2ed" if arm == "visual" else WHITE)
        txt(d, 26, y, name, 20, color, True)
        g = overall.loc[arm]
        obs = per[per.arm == arm].finishes.to_numpy()
        d.line((315, y, 540, y), FAINT, 2)
        d.line((ref, y - 25, ref, y + 25), "#98b2cd", 2)
        d.line((xp(obs.min()), y, xp(obs.max()), y), color, 3)
        for i, v in enumerate(obs):
            dot(d, (xp(v), y + (i - (len(obs) - 1) / 2) * 9), color, 6)
        txt(d, 564, y, f"{obs.mean():.1f}", 21, color, True)
        txt(d, 654, y, f"{g.reserve * 120 / g.starts:.1f}", 20, INK)
        for x, panel in [(793, "changing"), (956, "shifted")]:
            v = panels[(panels.arm == arm) & (panels.panel == panel)].iloc[0]
            txt(d, x, y, f"{60 * v.finishes / v.starts:.1f}", 20, INK)
        txt(d, 1092, y, f"{g.cost * 100:.2f}%", 20, INK)
        delta = "Reference"
        if j:
            r = pairs[
                (pairs.panel == "all") & (pairs.reference == "baseline") & (pairs.arm == arm)
            ].iloc[0]
            delta = f"{(r.time_ratio - 1) * 100:+.1f}%"
        txt(d, 1244, y, delta, 19, color, True)
    txt(d, 315, 686, str(lo), 15, GREY)
    txt(d, 540, 686, str(hi), 15, GREY, False, "rm")
    txt(
        d,
        26,
        728,
        "Dots show training seeds. The blue line marks the baseline. M0 through T have no simulated cloud image. V restores the image.",
        18,
        INK,
        True,
    )
    txt(
        d,
        26,
        769,
        "Reserve counts finishes never below 300 m. Cost is the share of the deadline used, charging 100% for every failure.",
        18,
        GREY,
    )
    txt(
        d,
        26,
        808,
        "Time compares shared finishes with the baseline. Negative means faster. The table reports mean counts per seed.",
        18,
        GREY,
    )
    pic.save(REPORT / "scores.png")


def uncertainty():
    """Show the effect of changing one set of instruments at a time."""
    df = pd.read_csv(REPORT / "extra-pairs.csv")
    labels = {
        "baseline": "Autonomous",
        "visual": "Full cockpit",
        "ekf": "EKF",
        "stochastic": "Stochastic",
    }
    comparisons = [
        ("ekf", "visual"),
        ("stochastic", "ekf"),
        ("ekf", "baseline"),
        ("stochastic", "baseline"),
    ]
    pic = Image.new("RGB", (1270, 625), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1270, 96), INK)
    txt(d, 26, 30, "Do wind and climb estimates help the pilot finish?", 30, WHITE, True)
    txt(
        d,
        27,
        70,
        "Exploratory   /   120 paired courses   /   3 training seeds   /   differences in percentage points",
        19,
        "#c5e0ea",
    )
    txt(d, 26, 139, "Pilot and reference", 20, INK, True)
    data = df[df.panel == "all"].set_index(["arm", "reference"])
    limit = 5 * int(
        np.ceil(
            data[["finish_pp_lo", "finish_pp_hi", "reserve_pp_lo", "reserve_pp_hi"]]
            .abs()
            .max()
            .max()
            / 5
        )
    )
    for j, (arm, ref) in enumerate(comparisons):
        y = 211 + 79 * j + 18 * (j >= 2)
        d.rectangle((12, y - 34, 1257, y + 34), WHITE)
        txt(d, 26, y - 12, labels[arm], 21, INK, True)
        txt(d, 26, y + 14, "vs " + labels[ref], 17, GREY)
    for x, title, key, color in [
        (465, "Finished", "finish_pp", BLUE),
        (949, "Kept 300 m throughout and finished", "reserve_pp", TEAL),
    ]:
        txt(d, x - 168, 139, title, 20, INK, True)
        scale = 168 / limit
        for value in [-limit, 0, limit]:
            xpos = x + value * scale
            d.line((xpos, 171, xpos, 506), GREY if value == 0 else FAINT, 2)
            txt(d, xpos, 523, str(value), 16, GREY, False, "mm")
        for j, pair in enumerate(comparisons):
            row = data.loc[pair]
            y = 211 + 79 * j + 18 * (j >= 2)
            a, b = (x + scale * row[key + k] for k in ("_lo", "_hi"))
            d.line((a, y, b, y), color, 4)
            for edge in (a, b):
                d.line((edge, y - 7, edge, y + 7), color, 3)
            dot(d, (x + scale * row[key], y), color, 8)
            txt(d, x + 194, y, f"{row[key]:+.1f}", 20, color, True)
    txt(
        d,
        26,
        564,
        "Dots show the mean change. Bars show 95% paired bootstrap intervals. Right of zero favors the first pilot.",
        18,
        INK,
        True,
    )
    txt(
        d,
        26,
        597,
        "All four pilots see synthetic clouds. The stochastic pilot also has the EKF. Only the neural network chooses actions.",
        17,
        GREY,
    )
    pic.save(REPORT / "uncertainty.png")


def physics():
    pic = Image.new("RGB", (1290, 670), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1290, 92), INK)
    txt(d, 24, 29, "What the flight computer calculates", 30, WHITE, True)
    txt(
        d,
        25,
        67,
        "Declared 500 kg polar   /   clean wings   /   10 km remaining   /   no lift   /   no crosswind   /   TAS range 20–34 m/s",
        17,
        "#c8e8f1",
    )
    for j, (title, unit, lo, hi) in enumerate(
        [("Speed to fly", "km/h", 70, 130), ("Altitude spent over 10 km", "m", 120, 520)]
    ):
        x = 18 + j * 636
        d.rectangle((x, 110, x + 617, 545), WHITE)
        txt(d, x + 18, 141, title, 23, INK, True)
        txt(d, x + 593, 142, unit, 17, GREY, False, "rm")

        def pt(mc, val, x=x, lo=lo, hi=hi):
            return (x + 76 + mc / 3 * 508, 469 - 275 * (val - lo) / (hi - lo))

        for val in np.linspace(lo, hi, 5):
            xx, yy = pt(0, val)
            d.line((xx, yy, xx + 508, yy), FAINT, 1)
            txt(d, xx - 12, yy, str(int(val)), 16, GREY, False, "rm")
        for mc in np.arange(0, 3.01, 0.5):
            xx, yy = pt(mc, lo)
            txt(d, xx, 490, f"{mc:g}", 16, GREY, False, "mm")
        txt(d, x + 310, 522, "MacCready setting  (m/s)", 17, INK, True, "mm")
        for i, (tail, color, label) in enumerate(
            [(-6, ORANGE, "6 m/s headwind"), (0, BLUE, "Still air"), (6, TEAL, "6 m/s tailwind")]
        ):
            path = []
            for mc in np.linspace(0, 3, 181):
                v, g, w = speed(polar(), mc, tail, 0)
                path.append(pt(mc, [3.6 * v, 10000 * w / g][j]))
            line(d, np.round(path).astype(int), color, 3)
            for k in range(0, 181, 30):
                dot(d, path[k], color, 5)
            if not j:
                dot(d, (50 + 395 * i, 578), color, 7)
                txt(d, 68 + 395 * i, 578, label, 19, color, True)
    txt(
        d,
        25,
        633,
        "The curves stop accelerating at the simulator’s cruise limit. The policy can choose a different speed at every second.",
        18,
        INK,
    )
    pic.save(REPORT / "polar.png")


def select(df, choice, kind):
    reps = {"baseline": 0, **choice["representatives"]}
    arms = ["baseline", "m0", "m2", "visual"]
    g = df[df.train_seed == df.arm.map(reps)]
    a, b = [g[g.arm == name].set_index("seed").sort_index() for name in ("baseline", "visual")]
    if kind == "shared":
        mask = a.finish.eq(1) & b.finish.eq(1)
        metric = (b.seconds / a.seconds)[mask]
    else:
        mask = a.finish.ne(b.finish) & a.panel.eq("shifted")
        if not mask.any():
            mask = a.panel.eq("shifted")
        metric = a.km[mask]
    seed = int((metric - metric.median()).abs().idxmin())
    return g[g.seed == seed].set_index("arm").loc[arms].reset_index().to_dict("records")


def replay(row):
    case = next(c for c in launches("test") if c[3] == row["seed"])
    details = []
    check, z, wp = fly(row["arm"], row["train_seed"], case, details=details)
    for k, v in row.items():
        if isinstance(v, float):
            np.testing.assert_allclose(check[k], v, atol=1e-8, rtol=1e-9)
        else:
            assert check[k] == v, (k, check[k], v)
    return z, np.asarray(details, dtype=float), wp


def traces(kind, rerun):
    choice = json.loads((REPORT / "selection.json").read_text())
    rows = select(pd.read_csv(REPORT / "test.csv"), choice, kind)
    path = REPORT / (kind + ".npz")
    metadata = path.with_suffix(".json")
    if rerun:
        with ProcessPoolExecutor(max_workers=4, initializer=study.B.one_thread) as pool:
            flights = list(pool.map(replay, rows))
        wp = flights[0][2]
        arrays = {"wp": wp}
        for r, (log, details, waypoints) in zip(rows, flights, strict=True):
            np.testing.assert_array_equal(wp, waypoints)
            arrays[r["arm"]] = log
            arrays[r["arm"] + "_computer"] = details
        np.savez_compressed(path, **arrays)
        data = dict(
            rows=rows,
            sha256=digest(path),
            trajectory="x y alt tas bank yaw_rate lift remaining heading".split(),
            computer="tick sensed_tas sensed_bank mc stf wp_margin finish_margin mean sd bank_request speed_request".split(),
        )
        metadata.write_text(json.dumps(data, indent=2) + "\n")
    data = json.loads(metadata.read_text())
    assert data["rows"] == rows and data["sha256"] == digest(path)
    with np.load(path) as z:
        return (
            rows,
            {r["arm"]: z[r["arm"]] for r in rows},
            {r["arm"]: z[r["arm"] + "_computer"] for r in rows},
            z["wp"],
        )


def draw(kind, rerun):
    rows, logs, computers, wp = traces(kind, rerun)
    bounds = extent(logs, wp)
    end = max(len(z) - 1 for z in logs.values())
    top = max(z[:, ALT].max() for z in logs.values())
    first = rows[0]
    pic = Image.new("RGB", (1490, 837), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1490, 92), INK)
    title = (
        "A shared finish for baseline and V"
        if kind == "shared"
        else "Different outcomes in shifted weather"
    )
    txt(d, 22, 29, title, 28, WHITE, True)
    txt(
        d,
        23,
        66,
        f"{first['km']:.1f} km    /    {first['panel']} weather    /    {first['condition']}    /    seed {first['seed']}    /    north up",
        18,
        "#cbe7eb",
    )
    maps = {}
    for j, r in enumerate(rows):
        name = r["arm"]
        color = COLORS[name]
        z = logs[name]
        x = 12 + j * 369
        d.rectangle((x, 106, x + 358, 759), WHITE)
        txt(d, x + 14, 133, NAMES[name], 21, color, True)
        box = x + 10, 194, 338, 255
        course(d, box, wp, bounds)
        xy = coords(z[:, :2], box, *bounds)[0]
        curve = np.column_stack(
            [x + 13 + 332 * np.arange(len(z)) / end, 717 - 96 * z[:, ALT] / top]
        ).astype(int)
        y = 717 - 96 * 300 / top
        d.rectangle((x + 13, y, x + 345, 717), "#fff0e4")
        d.line((x + 13, y, x + 345, y), ORANGE, 1)
        for k, title in enumerate(("Altitude", "Actual TAS", "MC setting", "Calculated TAS")):
            txt(d, x + 15 + 165 * (k % 2), 472 + (k // 2) * 68, title, 16, GREY)
        txt(d, x + 13, 601, "Altitude above ground", 15, GREY)
        txt(d, x + 13, 738, "0 min", 14, GREY)
        txt(d, x + 345, 738, f"{end / 60:.1f} min", 14, GREY, False, "rm")
        maps[name] = xy, curve, x
    txt(
        d,
        19,
        783,
        "M0 and M2 have instruments only. Baseline and V also see the simulated cloud grid. Only M2 and V receive calculated speeds in this comparison.",
        17,
        INK,
        True,
    )
    txt(
        d,
        19,
        814,
        "One clock and common scales. Orange shading marks the 300 m reserve. A dash indicates an unavailable observation. The policy selects the actual commands.",
        17,
        GREY,
    )

    def frame(t):
        canvas = pic.copy()
        pen = ImageDraw.Draw(canvas)
        txt(pen, 1454, 39, clock(t), 28, WHITE, True, "rm")
        for r in rows:
            name = r["arm"]
            color = COLORS[name]
            z = logs[name]
            xy, curve, x = maps[name]
            i = min(t, len(z) - 1)
            line(pen, xy[: i + 1], color, 3)
            line(pen, curve[: i + 1], color, 2)
            dot(pen, curve[i], color)
            label = f"{z[i, 7] / 1000:.1f} km left"
            if i == len(z) - 1:
                label = r["outcome"].replace("_", " ").capitalize() + "   " + clock(i)
                dot(pen, xy[i], TEAL if r["finish"] else ORANGE, 7)
            else:
                plane(pen, *xy[i], z[i, HEADING], color)
            txt(pen, x + 14, 168, label, 18, INK, True)
            mc = stf = "—"
            if i < len(computers[name]):
                a, b = computers[name][i, 3:5]
                if np.isfinite(a):
                    mc = f"{a:.1f} m/s"
                if np.isfinite(b):
                    stf = f"{b * 3.6:.0f} km/h"
            for k, v in enumerate([f"{z[i, ALT]:.0f} m", f"{z[i, TAS] * 3.6:.0f} km/h", mc, stf]):
                txt(pen, x + 15 + 165 * (k % 2), 500 + (k // 2) * 68, v, 21, INK, True)
        return canvas

    ticks = np.unique(
        np.r_[np.linspace(0, end, 180, dtype=int), [len(z) - 1 for z in logs.values()]]
    )
    frame(end).save(REPORT / f"{kind}.png")
    frames = (frame(int(t)).quantize(colors=128, dither=Image.Dither.NONE) for t in ticks)
    path = REPORT / f"{kind}.gif"
    next(frames).save(
        path,
        save_all=True,
        append_images=frames,
        loop=0,
        disposal=1,
        duration=[650] + [90] * (len(ticks) - 2) + [2800],
    )
    with Image.open(path) as im:
        assert im.n_frames == len(ticks)
        for i in range(im.n_frames):
            im.seek(i)
            im.load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=["scores", "polar", "shared", "shifted", "uncertainty"],
        default=["scores", "polar", "shared", "shifted"],
    )
    args = parser.parse_args()
    for name in args.plots:
        if name == "scores":
            scores()
        elif name == "uncertainty":
            uncertainty()
        elif name == "polar":
            physics()
        else:
            draw(name, args.replay)
