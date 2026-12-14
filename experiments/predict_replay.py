"""Audited comparison of five pilots on two matched launches."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from autonomous_replays import clock
from cockpit_dashboard import course as dashboard_course
from cockpit_train import digest, study
from PIL import Image, ImageDraw
from predict_charts import COLORS, NAMES
from predict_data import REPORT, launches
from predict_eval import fly
from roll_replays import plane, txt
from thermal_eval import ALT, HEADING, TAS
from thermal_visuals import BG, GREY, INK, WHITE, coords, course, dot, extent, line


def select(df, pick, kind):
    reps = {"baseline": 0, **pick["representatives"]}
    sub = df[df.train_seed == df.arm.map(reps)]
    base = sub[sub.arm == "baseline"].set_index("seed").sort_index()
    other = sub[sub.arm == pick["nominee"]].set_index("seed").sort_index()
    if kind == "shared":
        eligible = (base.finish == 1) & (other.finish == 1)
        measure = (other.seconds / base.seconds)[eligible]
    else:
        eligible = (base.panel == "shifted") & (base.finish != other.finish)
        measure = base.km[eligible]
    if measure.empty:
        raise ValueError("No eligible case to illustrate")
    seed = int((measure - measure.median()).abs().idxmin())
    return sub[sub.seed == seed].set_index("arm").loc[list(NAMES)].reset_index().to_dict("records")


def replay(row):
    case = next(c for c in launches("test") if c[3] == row["seed"])
    details = []
    r, log, wp = fly(row["arm"], row["train_seed"], case, details=details)
    for k, v in row.items():
        if isinstance(v, float):
            np.testing.assert_allclose(r[k], v, rtol=1e-9, atol=1e-8)
        else:
            assert r[k] == v, (k, r[k], v)
    return log, np.array(details, float), wp


def save(rows, flights, kind):
    arrays = {"wp": flights[0][2]}
    for row, (log, d, wp) in zip(rows, flights, strict=True):
        np.testing.assert_array_equal(arrays["wp"], wp)
        arrays[row["arm"]] = log
        arrays[row["arm"] + "_computer"] = d
    path = REPORT / (kind + ".npz")
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                rows=rows,
                sha256=digest(path),
                trajectory="x y alt tas bank yaw_rate lift remaining heading".split(),
                computer="tick sensed_tas sensed_bank mc stf wp_margin finish_margin mean sd bank_request speed_request".split(),
            ),
            indent=2,
        )
        + "\n"
    )


def movie(rows, kind):
    path = REPORT / (kind + ".npz")
    data = json.loads(path.with_suffix(".json").read_text())
    assert rows == data["rows"] and digest(path) == data["sha256"]
    with np.load(path) as pack:
        logs = {a: pack[a] for a in NAMES}
        wp = pack["wp"]
    first = rows[0]
    bounds = extent(logs, wp)
    end = max(len(z) - 1 for z in logs.values())
    ceiling = 100 * np.ceil(max(z[:, ALT].max() for z in logs.values()) / 100)
    bg = Image.new("RGB", (1520, 750), BG)
    d = ImageDraw.Draw(bg)
    d.rectangle((0, 0, 1520, 95), INK)
    title = "Shared finish" if kind == "shared" else "Different outcomes"
    txt(d, 24, 31, title + "   /   " + first["panel"].capitalize() + " weather", 30, WHITE, True)
    txt(
        d,
        25,
        69,
        f"{first['km']:.1f} km    /    {first['condition']}    /    launch {first['seed']}    /    north up    /    one shared clock",
        19,
        "#cae3ed",
    )
    xy = {}
    hxy = {}
    for j, (a, z) in enumerate(logs.items()):
        x = 12 + j * 302
        d.rectangle((x, 106, x + 288, 649), WHITE)
        txt(d, x + 13, 136, NAMES[a], 21, COLORS[a], True)
        box = x + 9, 195, 270, 236
        course(d, box, wp, bounds)
        xy[a] = coords(z[:, :2], box, *bounds)[0]
        txt(d, x + 14, 458, "Height", 17, GREY)
        txt(d, x + 143, 458, "Airspeed", 17, GREY)
        d.rectangle((x + 14, 515, x + 272, 606), "#f3f7fa")
        floor = 606 - 91 * 300 / ceiling
        d.rectangle((x + 14, floor, x + 272, 606), "#fce5d4")
        d.line((x + 14, floor, x + 272, floor), "#c77136", 1)
        hxy[a] = (
            np.column_stack(
                [x + 14 + np.arange(len(z)) * 258 / end, 606 - z[:, ALT] * 91 / ceiling]
            )
            .round()
            .astype(int)
        )
        txt(d, x + 14, 626, "0 min", 14, GREY)
        txt(d, x + 272, 626, f"{end / 60:.1f} min", 14, GREY, False, "rm")
    txt(
        d,
        26,
        679,
        "All pilots see the same cloud field. The four cockpit pilots receive the same instrument types. Each neural network controls bank and speed.",
        18,
        INK,
        True,
    )
    txt(
        d,
        26,
        719,
        "The lower traces show height above the simulated surface. Orange marks the 300 m reserve. Each track stops when that flight ends.",
        18,
        GREY,
    )

    def frame(t):
        im = bg.copy()
        d = ImageDraw.Draw(im)
        txt(d, 1493, 44, clock(t), 28, WHITE, True, "rm")
        for j, row in enumerate(rows):
            a = row["arm"]
            x = 12 + j * 302
            z = logs[a]
            i = min(len(z) - 1, t)
            col = COLORS[a]
            done = i == len(z) - 1
            status = (
                row["outcome"].replace("_", " ").capitalize() + "   " + clock(i)
                if done
                else f"Bank   {np.degrees(z[i, 4]):+.0f}°"
            )
            txt(d, x + 14, 170, status, 18, INK, True)
            line(d, xy[a][: i + 1 : 3], col, 2)
            if done:
                dot(d, xy[a][i], col if row["finish"] else "#bf4822", 7)
            else:
                plane(d, *xy[a][i], z[i, HEADING], col)
            txt(d, x + 14, 487, f"{z[i, ALT]:.0f} m", 21, INK, True)
            txt(d, x + 143, 487, f"{3.6 * z[i, TAS]:.0f} km/h", 21, INK, True)
            line(d, hxy[a][: i + 1 : 5], col, 2)
            dot(d, hxy[a][i], col, 4)
        return im

    frame(end).save(REPORT / f"{kind}.png")
    ticks = np.unique(
        np.r_[np.linspace(0, end, 155, dtype=int), [len(z) - 1 for z in logs.values()]]
    )
    frames = (frame(int(t)).quantize(colors=128, dither=Image.Dither.NONE) for t in ticks)
    dest = REPORT / f"{kind}.gif"
    next(frames).save(
        dest,
        save_all=True,
        append_images=frames,
        loop=0,
        disposal=1,
        duration=[700] + [95] * (len(ticks) - 2) + [3000],
    )
    with Image.open(dest) as im:
        assert im.n_frames == len(ticks)
        for i in range(im.n_frames):
            im.seek(i)
            im.load()


def dashboard(cases, pick):
    template = Path(__file__).with_name("cockpit_dashboard.html").read_text(encoding="utf8")
    data = {k: dashboard_course(REPORT / k) for k in cases}
    for k, rows in cases.items():
        assert set(data[k]["planes"]) == set(NAMES)
        first = rows[0]
        text = f"{first['panel'].capitalize()} · {first['km']:.1f} km · {first['condition'].capitalize()}"
        template = re.sub(f'(<option value="{k}">)[^<]+', lambda m: m[1] + text, template)
    template = re.sub("const nameMap=.*?;", "const nameMap=" + json.dumps(NAMES) + ";", template)
    template = template.replace("j?'visual'", "j?" + json.dumps(pick["nominee"]))
    template = re.sub(
        "M0 and M2.*?</footer>",
        "All pilots see simulated clouds. Only the baseline lacks the new cockpit.</footer>",
        template,
    )
    template = template.replace("Cross-country flight replay", "Predictive training replay")
    template = template.replace("limit*.37", "limit*.41")
    assert "/*FLIGHTS*/{}" in template and "'visual'" not in template and "M0" not in template
    (REPORT / "replay.html").write_text(
        template.replace("/*FLIGHTS*/{}", json.dumps(data, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    pick = json.loads((REPORT / "selection.json").read_text())
    df = pd.read_csv(REPORT / "test.csv")
    cases = {k: select(df, pick, k) for k in ("shared", "shifted")}
    if args.replay:
        with ProcessPoolExecutor(max_workers=8, initializer=study.B.one_thread) as pool:
            futures = {k: [pool.submit(replay, r) for r in rows] for k, rows in cases.items()}
            for k, rows in cases.items():
                save(rows, [f.result() for f in futures[k]], k)
    dashboard(cases, pick)
    for k, rows in cases.items():
        movie(rows, k)
