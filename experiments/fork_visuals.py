"""Compare synchronized flights using the audited one-second trajectories."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from autonomous_replays import clock
from fork_eval import fly, launches
from fork_flights import OPTIONS, OUT, REPORT, digest, study
from PIL import Image, ImageDraw
from reserve_eval import signals
from roll_replays import plane, txt
from thermal_eval import ALT, BANK, HEADING
from thermal_visuals import BG, BLUE, FAINT, GREY, INK, WHITE, coords, course, dot, extent, line

TEAL = "#007664"
RUST = "#b84716"
VIOLET = "#775195"
SEA = "#116a89"
NAMES = dict(
    baseline="Autonomous baseline",
    practice="Extra practice",
    short="2-minute labels",
    long="8-minute labels",
    value="Learned values",
)
TITLES = ["Baseline", "Leave now", "One more orbit", "Two more orbits", "Seek 80 m"]
COLORS = [BLUE, TEAL, VIOLET, SEA, "#965919"]


def animation(name, frame, ticks):
    target = REPORT / f"{name}.gif"
    frame(ticks[-1]).save(target.with_suffix(".png"))
    frames = (frame(int(i)).quantize(colors=128, dither=Image.Dither.NONE) for i in ticks)
    next(frames).save(
        target,
        save_all=True,
        append_images=frames,
        loop=0,
        disposal=1,
        duration=[600] + [85] * (len(ticks) - 2) + [3000],
    )
    with Image.open(target) as gif:
        assert gif.n_frames == len(ticks)
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()


def scenario(replay):
    # First balanced split where the two scoring horizons lead to opposite outcomes.
    cases = pd.read_csv(REPORT / "probe-choices.csv").sort_values("seed")
    raw = pd.read_csv(REPORT / "probe.csv")
    for case in cases.itertuples():
        rows = raw[raw.seed == case.seed].set_index("option").loc[list(OPTIONS)]
        if (
            case.possible_finishes in (2, 3)
            and rows.loc[case.short, "finish"] != rows.loc[case.long, "finish"]
        ):
            break
    else:
        raise ValueError("Missing illustrative fork")
    file = REPORT / "fork.npz"
    if replay:
        shutil.copyfile(OUT / "probe" / f"trace-{case.seed}.npz", file)
    with np.load(file) as z:
        wp = z["wp"]
        logs = {k: z[k] for k in OPTIONS}
    for k, x in logs.items():
        assert (x[0] == logs["normal"][0]).all() and len(x) == rows.loc[k, "end_s"] + 1
        np.testing.assert_allclose(x[:, 2].min(), rows.loc[k, "minimum"])
    info = dict(
        seed=int(case.seed),
        sha256=digest(file),
        tick=int(case.tick),
        fields=["x", "y", "alt", "tas", "bank", "remaining", "heading"],
        short=case.short,
        long=case.long,
        task_cost=case.hindsight,
    )
    meta = REPORT / "fork.json"
    if replay:
        meta.write_text(json.dumps(info, indent=2) + "\n")
    else:
        assert info == json.loads(meta.read_text())
    return rows, logs, wp


def fork_picture(replay):
    rows, logs, wp = scenario(replay)
    start = rows.iloc[0]
    end = max(len(x) - 1 for x in logs.values())
    zoom = np.concatenate([x[:121, :2] for x in logs.values()])
    whole = extent(logs, wp)
    pic = Image.new("RGB", (1320, 828), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1320, 100), INK)
    txt(d, 25, 31, "One thermal, five possible flights", 31, WHITE, True)
    txt(
        d,
        26,
        73,
        f"At {clock(start.tick)}    /    {start.altitude:.0f} m indicated    /    {start.remaining / 1000:.1f} km left    /    {start.panel} weather    /    seed {start.seed}",
        18,
        "#cbe7eb",
    )
    txt(d, 1294, 72, "since decision", 16, "#cbe7eb", False, "rm")
    xy = []
    for j, (key, log) in enumerate(logs.items()):
        r = rows.loc[key]
        x = 15 + 259 * j
        d.rectangle((x, 113, x + 250, 748), WHITE)
        txt(d, x + 13, 138, TITLES[j], 22, COLORS[j], True)
        msg = (
            "Policy throughout"
            if not j
            else (f"Hold {r.hold_s} s, then exit" if r.hold_s else "Start exit at once")
        )
        txt(d, x + 13, 170, msg, 17, GREY)
        box = x + 8, 195, 234, 193
        d.rectangle((x + 8, 195, x + 242, 388), "#f5f9fb")
        close, scale = coords(log[:121, :2], box, zoom.min(0), zoom.max(0))
        dot(d, close[0], INK)
        d.line((x + 20, 235, x + 20 + 500 * scale, 235), GREY, 2)
        txt(d, x + 20, 218, "500 m", 13, GREY)
        box = x + 8, 401, 234, 200
        course(d, box, wp, whole)
        track = coords(log[:, :2], box, *whole)[0]
        xy.append((close, track))
        txt(d, x + 13, 679, "Score at 2 / 8 min", 16, GREY)
        txt(d, x + 13, 714, f"{r.value_120:+.2f}   /   {r.value_480:+.2f}", 20, INK, True)
    txt(
        d,
        19,
        773,
        "Top    First 2 minutes, same scale       /       Bottom    Rest of the course from the same decision point       /       North up",
        17,
        INK,
        True,
    )
    txt(
        d,
        19,
        805,
        "Training maneuvers last at most 130 s. The baseline then resumes control. Scores combine distance, energy and penalties in km.",
        17,
        GREY,
    )

    def frame(t):
        canvas = pic.copy()
        pen = ImageDraw.Draw(canvas)
        txt(pen, 1294, 30, "+" + clock(t), 27, WHITE, True, "rm")
        for j, log in enumerate(logs.values()):
            x = 15 + 259 * j
            close, track = xy[j]
            i = min(len(log) - 1, t)
            a = min(120, i)
            color = COLORS[j]
            line(pen, close[: a + 1], color, 3)
            plane(pen, *close[a], log[a, 6], color)
            line(pen, track[: i + 1], color, 2)
            if i == len(log) - 1:
                success = bool(rows.iloc[j].finish)
                msg = "Finished" if success else rows.iloc[j].outcome.replace("_", " ").capitalize()
                color = TEAL if success else RUST
                dot(pen, track[i], color, 6)
                msg += f"   +{clock(i)}"
            else:
                plane(pen, *track[i], log[i, 6], color)
                msg = f"{log[i, 2]:.0f} m    /    {log[i, 5] / 1000:.1f} km left"
            txt(pen, x + 13, 632, msg, 18, color, True)
        return canvas

    ticks = np.unique(
        np.r_[
            np.arange(0, 121, 2),
            np.linspace(120, end, 145, dtype=int),
            [len(z) - 1 for z in logs.values()],
        ]
    )
    animation("fork", frame, ticks)


def grid():
    # One column per actual probe. Outcomes align vertically within every launch.
    raw = pd.read_csv(REPORT / "probe.csv")
    choices = pd.read_csv(REPORT / "probe-choices.csv").set_index("seed")
    summary = pd.read_csv(REPORT / "probe-summary.csv").set_index("rule")
    g = raw[raw.option == "normal"].sort_values(["panel", "altitude"])
    table = raw.set_index(["seed", "option"])
    im = Image.new("RGB", (1416, 710), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1416, 95), INK)
    txt(d, 24, 31, "Does the departure change the outcome?", 30, WHITE, True)
    txt(
        d,
        25,
        71,
        "41 independent encounters   /   one column per flight, sorted by height within weather panel   /   all choices replayed to task end",
        18,
        "#cbe7eb",
    )
    palette = ["#c85c37", "#eab447", "#147968"]
    for i, label in enumerate(
        ["Did not finish", "Finished, dipped below 300 m", "Finished with reserve"]
    ):
        x = [24, 246, 595][i]
        d.rounded_rectangle((x, 117, x + 19, 136), 4, fill=palette[i])
        txt(d, x + 30, 126, label, 17, INK)

    def xp(i):
        return 245 + 23 * i + 18 * (i >= g.panel.eq("changing").sum())

    for panel in ("changing", "shifted"):
        ix = np.flatnonzero(g.panel.eq(panel))
        x = xp(ix[0])
        txt(d, x, 181, f"{panel.capitalize()}   /   {len(ix)} encounters", 17, INK, True)
        d.line((x, 201, xp(ix[-1]) + 19, 201), GREY, 1)
    txt(d, 1240, 181, "Finish", 17, INK, True)
    txt(d, 1320, 181, "Reserve", 17, INK, True)
    for j, (rule, title) in enumerate(
        zip(
            [*OPTIONS, "short", "long", "learned", "hindsight"],
            [*TITLES, "2-min hindsight", "8-min hindsight", "Cockpit estimate", "Task hindsight"],
            strict=True,
        )
    ):
        y = 236 + j * 41 + 19 * (j >= 5)
        d.rectangle((13, y - 19, 1403, y + 19), WHITE)
        txt(d, 24, y, title, 18, INK, j in (0, 7))
        for k, seed in enumerate(g.seed):
            option = rule if rule in OPTIONS else choices.loc[seed, rule]
            row = table.loc[(seed, option)]
            x = xp(k)
            color = palette[int(row.finish + row.reserve)]
            d.rounded_rectangle((x, y - 13, x + 19, y + 13), 3, fill=color)
        r = summary.loc[rule]
        for x, v in [(1258, r.finishes), (1346, r.reserve)]:
            txt(d, x, y, int(v), 19, INK, True, "mm")
    txt(
        d,
        23,
        633,
        "The top five rows change a single decision. The bottom four pick among those same futures. Only the cockpit estimate predicts from past observations.",
        17,
        INK,
    )
    txt(
        d,
        23,
        674,
        "Hindsight uses future data and is unavailable to the pilot. All rows use the original autonomous pilot after the initial maneuver.",
        17,
        GREY,
    )
    im.save(REPORT / "outcomes.png")


def chart():
    scores = pd.read_csv(REPORT / "overall.csv").set_index("arm")
    per = pd.read_csv(REPORT / "per-seed.csv")
    pairs = pd.read_csv(REPORT / "pairs.csv")
    nominee = json.loads((REPORT / "selection.json").read_text())["nominee"]
    pic = Image.new("RGB", (1340, 680), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1340, 93), INK)
    txt(d, 26, 30, "Do counterfactuals improve autonomous flying?", 31, WHITE, True)
    txt(
        d,
        27,
        69,
        "120 matched tasks   /   60 changing and 60 shifted   /   three training seeds per method   /   all controls autonomous",
        18,
        "#cbe7eb",
    )
    for x, title, unit in [
        (24, "Pilot", ""),
        (300, "Finishes", "per 120 starts"),
        (629, "Reserve", "per 120"),
        (769, "Cost", "lower is better"),
        (946, "Time", "shared finishes"),
        (1136, "Circling", "shared finishes"),
    ]:
        txt(d, x, 129, title, 21, INK, True)
        txt(d, x, 156, unit, 16, GREY)
    lo, hi = per.finishes.min() - 1, per.finishes.max() + 1

    def xp(v):
        return 302 + 214 * (v - lo) / (hi - lo)

    for j, (key, name) in enumerate(NAMES.items()):
        y = 209 + j * 65
        g = scores.loc[key]
        vals = per[per.arm == key].finishes.values
        ref = xp(scores.loc["baseline"].finishes)
        d.rectangle((13, y - 29, 1326, y + 29), WHITE if key != nominee else "#dcf2ea")
        color = BLUE if j == 0 else TEAL if key == nominee else INK
        txt(d, 24, y, name, 20, color, True)
        d.line((302, y, 516, y), FAINT, 2)
        d.line((ref, y - 25, ref, y + 25), "#96aeca", 2)
        d.line((xp(vals.min()), y, xp(vals.max()), y), color, 2)
        for i, v in enumerate(vals):
            dot(d, (xp(v), y + (i - (len(vals) - 1) / 2) * 8), color, 6)
        txt(d, 548, y, f"{vals.mean():.1f}", 20, color, True)
        txt(d, 630, y, f"{g.reserve * 120 / g.starts:.1f}", 20, color)
        txt(d, 770, y, f"{100 * g.cost:.2f}%", 20, color)
        if j:
            p = pairs[
                (pairs.arm == key) & (pairs.panel == "all") & (pairs.reference == "baseline")
            ].iloc[0]
            txt(d, 948, y, f"{100 * (p.time_ratio - 1):+.1f}%", 20, color, True)
            txt(d, 1137, y, f"{p.circle_min:+.1f} min", 20, color, True)
        else:
            for x in (948, 1137):
                txt(d, x, y, "Reference", 18, color)
    txt(d, 300, 515, str(lo), 15, GREY)
    txt(d, 516, 515, str(hi), 15, GREY, False, "rm")
    txt(
        d,
        24,
        557,
        "Dots show individual training seeds. Counts are averages. The blue line marks the baseline. Green marks the validation nominee.",
        17,
        INK,
        True,
    )
    txt(
        d,
        24,
        598,
        "Reserve counts finishes that stayed at or above 300 m. Cost charges the full deadline for a failure and elapsed time for a finish.",
        17,
        GREY,
    )
    txt(
        d,
        24,
        638,
        "Time and circling compare each method with the baseline only on courses both finished. Negative values mean less time.",
        17,
        GREY,
    )
    pic.save(REPORT / "scores.png")


def select(df, choice, kind):
    key = choice["nominee"]
    rep = choice["representatives"][key]
    a = df[df.arm == "baseline"].set_index("seed")
    b = df[(df.arm == key) & (df.train_seed == rep)].set_index("seed").loc[a.index]
    if kind == "shared":
        both = a.finish.eq(1) & b.finish.eq(1)
        metric = (b.seconds / a.seconds)[both]
    else:
        split = a.finish.ne(b.finish)
        if (split & a.panel.eq("shifted")).any():
            split &= a.panel.eq("shifted")
        metric = a.km[split]
    seed = int((metric - metric.median()).abs().sort_index().idxmin())
    return [dict(seed=seed, **table.loc[seed].to_dict()) for table in (a, b)]


def refly(row):
    case = next(c for c in launches("test") if c[3] == row["seed"])
    result, log, wp = fly(row["arm"], row["train_seed"], case)
    for k, v in row.items():
        if isinstance(v, float):
            np.testing.assert_allclose(result[k], v, atol=1e-8, rtol=1e-9)
        else:
            assert result[k] == v, (k, result[k], v)
    return log, wp


def comparison(kind, replay):
    choice = json.loads((REPORT / "selection.json").read_text())
    rows = select(pd.read_csv(REPORT / "test.csv"), choice, kind)
    file = REPORT / f"{kind}.npz"
    meta = file.with_suffix(".json")
    if replay:
        with ProcessPoolExecutor(max_workers=2, initializer=study.B.one_thread) as pool:
            (left, wp), (right, wp2) = pool.map(refly, rows)
        np.testing.assert_array_equal(wp, wp2)
        np.savez_compressed(file, baseline=left, nominee=right, wp=wp)
        meta.write_text(
            json.dumps(
                dict(
                    rows=rows,
                    sha256=digest(file),
                    fields="x y altitude tas bank yaw_rate lift remaining heading".split(),
                ),
                indent=2,
            )
            + "\n"
        )
    saved = json.loads(meta.read_text())
    assert saved["rows"] == rows and saved["sha256"] == digest(file)
    with np.load(file) as z:
        logs = [z["baseline"], z["nominee"]]
        wp = z["wp"]
    bounds = extent(dict(enumerate(logs)), wp)
    end = max(len(z) - 1 for z in logs)
    top = max(z[:, ALT].max() for z in logs)
    ref = rows[0]
    pic = Image.new("RGB", (1160, 739), BG)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1160, 91), INK)
    title = "A shared finish" if kind == "shared" else "One finish, one missed task"
    txt(d, 22, 29, title, 29, WHITE, True)
    txt(
        d,
        23,
        66,
        f"{ref['km']:.1f} km    /    {ref['panel']} weather    /    {ref['condition']}    /    seed {ref['seed']}    /    north up",
        18,
        "#cbe7eb",
    )
    graphics = []
    for j, (r, z) in enumerate(zip(rows, logs, strict=True)):
        x = 16 + 570 * j
        color = (BLUE, TEAL)[j]
        d.rectangle((x, 106, x + 557, 677), WHITE)
        txt(d, x + 15, 135, NAMES[r["arm"]], 21, color, True)
        box = x + 12, 162, 533, 299
        course(d, box, wp, bounds)
        path = coords(z[:, :2], box, *bounds)[0]
        alt = np.column_stack(
            [x + 15 + 526 * np.arange(len(z)) / end, 635 - 90 * z[:, ALT] / top]
        ).astype(int)
        floor = 635 - 90 * 300 / top
        d.rectangle((x + 15, floor, x + 541, 635), "#ffece4")
        d.line((x + 15, floor, x + 541, floor), RUST, 1)
        txt(d, x + 15, 654, "0 min", 15, GREY)
        txt(d, x + 541, 654, f"{end / 60:.1f} min", 15, GREY, False, "rm")
        weak = signals(z) & (z[:, ALT] >= 900)
        graphics.append((color, x, path, alt, weak))
    txt(
        d,
        18,
        705,
        "Altitude AGL    /    shaded below 300 m    /    orange trace marks weak turns at or above 900 m    /    same clock and scales",
        17,
        INK,
    )

    def frame(t):
        canvas = pic.copy()
        pen = ImageDraw.Draw(canvas)
        txt(pen, 1136, 40, clock(t), 28, WHITE, True, "rm")
        for j, (r, z) in enumerate(zip(rows, logs, strict=True)):
            color, x, path, alt, weak = graphics[j]
            i = min(t, len(z) - 1)
            label = f"{z[i, 7] / 1000:.1f} km left"
            if i == len(z) - 1:
                label = r["outcome"].replace("_", " ").capitalize() + "   " + clock(i)
            txt(pen, x + 541, 135, label, 18, INK, True, "rm")
            line(pen, path[: i + 1], color, 3)
            plane(pen, *path[i], z[i, HEADING], color)
            line(pen, alt[: i + 1], color)
            for a, b in np.flatnonzero(np.diff(np.r_[False, weak[: i + 1], False])).reshape(-1, 2):
                line(pen, alt[max(0, a - 1) : b], RUST, 3)
            dot(pen, alt[i], color)
            for k, (title, value) in enumerate(
                [
                    ("Height", f"{z[i, ALT]:.0f} m"),
                    ("Bank", f"{np.degrees(z[i, BANK]):+.0f}°"),
                    ("Weak turns", f"{weak[: i + 1].sum()} s"),
                    ("Below 300 m", f"{(z[1 : i + 1, ALT] < 300).sum()} s"),
                ]
            ):
                xx = x + 15 + k * 134
                txt(pen, xx, 484, title, 16, GREY)
                txt(pen, xx, 511, value, 20, INK, True)
        return canvas

    ticks = np.unique(np.r_[np.linspace(0, end, 207, dtype=int), [len(z) - 1 for z in logs]])
    animation(kind, frame, ticks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--plots",
        nargs="+",
        choices=["fork", "scores", "shared", "split"],
        default=["fork", "scores", "shared", "split"],
    )
    args = p.parse_args()
    for name in args.plots:
        if name == "fork":
            fork_picture(args.replay)
            grid()
        elif name == "scores":
            chart()
        else:
            comparison(name, args.replay)
