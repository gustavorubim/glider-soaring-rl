"""Matched fading-core effects, computed from observed tracks and energy."""

import numpy as np
import pandas as pd
from energy_study import OUT, REPORT
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, txt


def main():
    df = pd.read_csv(REPORT / "drills.csv")
    pic = Image.new("RGB", (1536, 950), PAPER)
    d = ImageDraw.Draw(pic)
    txt(d, 43, 42, "THERMAL DECISIONS    /    24 MATCHED APPROACHES PER CONDITION", 19, GRAY, True)
    txt(d, 42, 100, "How much time does an early exit buy?", 41, INK, True)
    txt(
        d,
        44,
        154,
        "Each line averages all approaches. The shaded minute marks the reduction in lift in the fading trials.",
        23,
        GRAY,
    )
    for j, (tag, name, color) in enumerate(
        [("hybrid", "Hybrid", COL[0]), ("leave", "Departure rule", COL[2])]
    ):
        x = 42 + 245 * j
        d.line((x, 207, x + 42, 207), color, 5)
        txt(d, x + 54, 207, name, 21, INK, True)
    for j, (scenario, title, alt) in enumerate(
        [
            ("steady", "Steady lift", 1100),
            ("fade", "Fading lift", 1100),
            ("low", "Fading lift", 800),
        ]
    ):
        x = 29 + j * 500
        d.rounded_rectangle((x, 249, x + 480, 863), 16, "white")
        txt(d, x + 21, 287, title, 25, INK, True)
        txt(d, x + 457, 287, f"{alt:,} m start", 20, GRAY, False, "rm")
        for k, (key, limit, units, step) in enumerate(
            [
                ("distance", 8, "Outbound distance (km)", 4),
                ("energy", 400, "Energy change (m)", 200),
            ]
        ):
            lower = 0 if k == 0 else -200
            y = 363 + 253 * k
            txt(d, x + 21, y - 27, units, 20, INK, True)

            def point(t, z):
                return x + 64 + 394 * t / 360, y + 170 * (limit - z) / (limit - lower)

            if scenario != "steady":
                d.rectangle((*point(100, limit), *point(160, lower)), "#faecd6")
            for mark in range(lower, limit + 1, step):
                left, level = point(0, mark)
                d.line((left, level, left + 394, level), LIGHT, 2)
                txt(d, left - 10, level, mark, 16, GRAY, False, "rm")
            for tick in [0, 120, 240, 360]:
                left, level = point(tick, lower)
                txt(d, left, level + 21, f"{tick} s", 16, GRAY, False, "mm")
            for arm, color in [("hybrid", COL[0]), ("leave", COL[2])]:
                values = []
                sub = df[(df.arm == arm) & (df.scenario == scenario)]
                for seed in sub.seed:
                    with np.load(OUT / "drills" / f"{scenario}-{seed}-{arm}.npz") as z:
                        sample = (
                            z["y"] / 1000
                            if not k
                            else z["alt"] - alt + (z["speed"] ** 2 - 625) / 19.62
                        )
                        values.append(np.r_[0.0, sample])
                means = np.mean(values, axis=0)
                assert abs(means[-1] - (sub.gain.mean() if k else sub.task_y.mean() / 1000)) < 1e-6
                coords = [point(i, v) for i, v in enumerate(means)]
                d.line(coords, color, 6 if arm == "hybrid" else 3)
                u, v = coords[-1]
                d.ellipse((u - 5, v - 5, u + 5, v + 5), color)
    txt(
        d,
        45,
        905,
        "At the low start the two traces overlap. Energy combines altitude and kinetic energy expressed as height.",
        21,
        GRAY,
    )
    pic.save(REPORT / "drills.png")


if __name__ == "__main__":
    main()
