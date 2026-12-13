"""Matched short-horizon cost after the first planner intervention on each fresh course."""

import numpy as np
import pandas as pd
from energy_replay import VERIFIED
from energy_scores import save
from energy_study import REPORT
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, txt


def load(seed, arm):
    with np.load(VERIFIED / "confirmation" / f"{seed}-completion-{arm}.npz") as z:
        return dict(zip(z["fields"], z["trace"].T, strict=True))


def events():
    df = pd.read_csv(REPORT / "confirmation" / "flights.csv")
    rows = []
    for seed, part in df.groupby("seed"):
        base = load(seed, "hybrid")
        for case in part.itertuples():
            if case.arm not in ("leave", "route") or pd.isna(case.first_s):
                continue
            s = load(seed, case.arm)
            i = int(case.first_s)
            j = i + 120
            if j >= min(len(base["x"]), len(s["x"])):
                continue
            assert s["remaining"][i] == base["remaining"][i]

            def energy(track):
                return track["alt"][j - 1] + track["speed"][j - 1] ** 2 / 19.62

            rows.append(
                dict(
                    arm=case.arm,
                    seed=seed,
                    second=i,
                    panel=case.panel,
                    family=case.family,
                    distance=s["remaining"][i],
                    height=s["indicated_alt"][i],
                    progress=base["remaining"][j] - s["remaining"][j],
                    energy=energy(s) - energy(base),
                    difference=case.finish - int(part[part.arm == "hybrid"].finish.item()),
                )
            )
    table = pd.DataFrame(rows)
    save(REPORT, "first-decisions", table)
    return table


def plot(df):
    pic = Image.new("RGB", (1536, 868), PAPER)
    d = ImageDraw.Draw(pic)
    txt(d, 43, 43, "FIRST DECISION    /    CONFIRMATION COURSES", 19, GRAY, True)
    txt(d, 41, 101, "Two minutes after leaving Hybrid’s flight path", 40, INK, True)
    txt(
        d,
        44,
        154,
        "Each dot is one matched start. Moving right means more progress. Moving down means spending more energy.",
        22,
        GRAY,
    )
    xlim = int(max(5, np.ceil(df.progress.abs().max() / 1000)))
    ylim = int(max(200, np.ceil(df.energy.abs().max() / 50) * 50))
    for ix, (key, name, color) in enumerate(
        [("leave", "Departure rule", COL[2]), ("route", "Route plan", COL[1])]
    ):
        x = 30 + ix * 749
        sub = df[df.arm == key]
        d.rounded_rectangle((x, 204, x + 727, 774), 17, "white")
        txt(d, x + 25, 245, name, 26, INK, True)
        txt(d, x + 700, 245, f"{len(sub)} flights", 20, GRAY, True, "rm")
        txt(
            d,
            x + 25,
            289,
            f"Median change    {sub.progress.median() / 1000:+.2f} km    /    {sub.energy.median():+.0f} m energy height",
            21,
            color,
            True,
        )

        def pos(u, v):
            return x + 392 + 293 * u / xlim, 505 - 162 * v / ylim

        for k in [-1, -0.5, 0, 0.5, 1]:
            u, v = pos(k * xlim, k * ylim)
            c = LIGHT if k else "#8ba3ac"
            d.line((u, 343, u, 667), c, 2)
            d.line((x + 99, v, x + 685, v), c, 2)
            txt(d, u, 691, f"{k * xlim:g}", 17, GRAY, False, "mm")
            txt(d, x + 88, v, f"{k * ylim:g} m", 17, GRAY, False, "rm")
        for row in sub.itertuples():
            u, v = pos(row.progress / 1000, row.energy)
            d.ellipse((u - 5, v - 5, u + 5, v + 5), color, "white", 1)
        txt(d, x + 392, 737, "Course progress relative to Hybrid (km)", 20, GRAY, True, "mm")
    txt(
        d,
        42,
        820,
        "Includes starts still flying in both versions after 120 seconds. Energy height combines altitude and airspeed.",
        21,
        GRAY,
    )
    pic.save(REPORT / "first-decisions.png")


if __name__ == "__main__":
    df = events()
    print(df.groupby("arm")[["progress", "energy"]].agg(["size", "median", "mean"]).round(2))
    plot(df)
