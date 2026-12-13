"""Plot paired qualification estimates and the prespecified lower-bound threshold."""

import pandas as pd
from phase_study import REPORT
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, RED, txt


def main():
    pairs = pd.read_csv(REPORT / "paired.csv")
    pilots = ["completion", "cruise"]
    weather = ["changing", "shifted"]
    changes = ["adaptive", "filter"]
    pairs = pairs[(pairs.panel.isin(weather)) & (pairs.reference == "original")]
    bounds = pairs[["finish_lo", "finish_hi", "safe_lo", "safe_hi"]].abs().max().max()
    limit = next(k for k in [15, 20, 25, 30, 35, 40, 50, 60, 80, 100] if k > bounds * 100)
    pic = Image.new("RGB", (1536, 881), PAPER)
    d = ImageDraw.Draw(pic)
    txt(d, 44, 40, "HELD-OUT FLIGHTS    /    SAME PILOT, SAME STARTS", 19, GRAY, True)
    txt(d, 44, 95, "Did smoothing preserve finishes and altitude reserve?", 40, INK, True)
    txt(
        d,
        46,
        151,
        "Difference from original control, in percentage points. Whiskers show 95% paired bootstrap intervals.",
        23,
        GRAY,
    )
    for i, agent in enumerate(pilots):
        y = 266 + 241 * i
        d.rounded_rectangle((30, y, 1506, y + 229), 13, "white")
        txt(d, 49, y + 37, agent.title(), 23, INK, True)
        for j, panel in enumerate(weather):
            txt(d, 213, y + 37 + 103 * j, panel.title(), 21, INK, True)
    for col, (k, title) in enumerate(
        [("finish", "Finishes"), ("safe", "Finishes with 300 m reserve")]
    ):
        x0 = 690 + 525 * col
        txt(d, x0, 209, title, 23, INK, True, "mm")

        def coord(points):
            return x0 + points * 200 / limit

        for points in (-limit, 0, limit):
            txt(d, coord(points), 246, f"{points:+d}" if points else "0", 17, GRAY, False, "mm")
        for i, agent in enumerate(pilots):
            top = 266 + i * 241
            for points in (-limit, 0, limit):
                d.line(
                    (coord(points), top + 9, coord(points), top + 222),
                    GRAY if not points else LIGHT,
                    1,
                )
            for y in range(top + 10, top + 220, 10):
                d.line((coord(-2), y, coord(-2), y + 5), RED, 2)
            for j, panel in enumerate(weather):
                for h, arm in enumerate(changes):
                    row = pairs[
                        (pairs.agent == agent) & (pairs.panel == panel) & (pairs.arm == arm)
                    ].iloc[0]
                    y = top + 37 + j * 103 + h * 44
                    c = COL[2 - h]
                    if col == 0:
                        txt(d, 341, y, "Adaptive" if not h else "Fixed", 20, c, True)
                    lo, mid, hi = (coord(row[k + s] * 100) for s in ("_lo", "", "_hi"))
                    d.line((lo, y, hi, y), c, 3)
                    for x in (lo, hi):
                        d.line((x, y - 6, x, y + 6), c, 2)
                    d.ellipse((mid - 7, y - 7, mid + 7, y + 7), c)
                    txt(
                        d,
                        x0 + 218,
                        y,
                        f"{row[k] * 100:+.1f}" if row[k] != 0 else "0.0",
                        18,
                        c,
                        True,
                    )
    txt(
        d,
        44,
        777,
        "The dashed red line marks −2 points. Each interval must start to its right for both outcomes in both weather panels.",
        21,
        INK,
        True,
    )
    txt(
        d,
        44,
        827,
        "60 matched courses per weather panel. Higher is better. Reserve finishes stayed at or above 300 m throughout the flight.",
        19,
        GRAY,
    )
    pic.save(REPORT / "intervals.png")


if __name__ == "__main__":
    main()
