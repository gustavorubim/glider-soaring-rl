"""Draw the study scorecard using one weight per flight."""

import pandas as pd
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LABEL, LIGHT, PAPER, REPORT, txt


def main():
    df = pd.read_csv(REPORT / "summary.csv")
    fam = pd.read_csv(REPORT / "families.csv")
    pic = Image.new("RGB", (1536, 1000), PAPER)
    d = ImageDraw.Draw(pic)
    txt(
        d,
        44,
        40,
        "ASK-21    /    PAIRED CONTROL STUDY                                       120 STARTS PER VERSION     •     720 FLIGHTS",
        20,
        GRAY,
        True,
    )
    txt(d, 42, 98, "How steady was the glider, and did it get home?", 43, INK, True)
    names = ["Original", "Bank filter", "Two-second hold"]
    for j, key in enumerate(["finished", "reserve", "roll_deg_s", "reversals_min"]):
        x = [405, 675, 946, 1220][j]
        txt(
            d,
            x,
            173,
            ["Finishes", "Reserve finishes", "Bank travel", "Rapid reversals"][j],
            23,
            INK,
            True,
        )
        txt(
            d,
            x,
            207,
            ["out of 120", "always ≥300 m", "degrees / second", "events / minute"][j],
            18,
            GRAY,
        )
    for p, agent in enumerate(["completion", "cruise"]):
        y = 235 + p * 181
        d.rounded_rectangle((30, y, 1506, y + 168), 12, "white")
        txt(d, 47, y + 35, agent.title(), 23, INK, True)
        for i, arm in enumerate(["original", "filter", "hold"]):
            cy = y + 35 + 49 * i
            txt(d, 200, cy, names[i], 21, COL[i], True)
            row = df[(df.agent == agent) & (df.arm == arm)].iloc[0]
            for j, key in enumerate(["finished", "reserve", "roll_deg_s", "reversals_min"]):
                x = [405, 675, 946, 1220][j]
                v = row[key]
                length = 166
                d.rectangle((x, cy - 9, x + length, cy + 9), LIGHT)
                d.rectangle((x, cy - 9, x + length * v / [120, 120, 15, 15][j], cy + 9), COL[i])
                txt(d, x + length + 13, cy, int(v) if j < 2 else f"{v:.1f}", 21, INK, True)
    txt(d, 44, 630, "Finishes by weather and course family", 27, INK, True)
    txt(d, 1490, 630, "20 starts per cell", 19, GRAY, False, "rm")
    d.rounded_rectangle((30, 669, 1506, 905), 12, "white")
    for i, name in enumerate(
        ["Ordinary", "Sparse lift", "Wind", "Narrow lift", "Many turns", "Combined"]
    ):
        txt(d, 462 + 184 * i, 702, name, 20, GRAY, True, "mm")
    for p, agent in enumerate(["completion", "cruise"]):
        cy = 772 + 83 * p
        txt(d, 48, cy, agent.title(), 22, INK, True)
        for j, arm in enumerate(["original", "filter", "hold"]):
            txt(d, 203, cy + 24 * j - 24, LABEL[j], 17, COL[j], True)
            for i, k in enumerate(["ordinary", "sparse", "wind", "narrow", "many", "combined"]):
                val = int(
                    fam[(fam.agent == agent) & (fam.arm == arm) & (fam.family == k)]
                    .iloc[0]
                    .finished
                )
                x = 462 + 184 * i
                txt(d, x, cy + 24 * j - 24, val, 19, COL[j], True, "mm")
    txt(
        d,
        44,
        937,
        "Motion rates average the policy-controlled portion of each flight. A rapid reversal requires two opposing changes of at least 10° in consecutive seconds.",
        18,
        GRAY,
    )
    txt(
        d,
        44,
        969,
        "Source   •   Frozen Completion and Cruise policies on the same 120 shifted skies. This screen uses a harder mix than the release benchmark.",
        18,
        GRAY,
    )
    pic.save(REPORT / "scorecard.png")


if __name__ == "__main__":
    main()
