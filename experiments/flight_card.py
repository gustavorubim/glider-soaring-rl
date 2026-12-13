"""Plot replicate spread separately from the number of distinct evaluation starts."""

import pandas as pd
from flight_train import REPORT
from PIL import Image, ImageDraw
from roll_replays import COL, GRAY, INK, LIGHT, PAPER, txt


def main():
    df = pd.read_csv(REPORT / "summary.csv").query("panel=='all'")
    assist = (
        pd.read_csv(REPORT / "assist-summary.csv")
        .query("panel=='all' and arm=='tracker'")
        .assign(variant="assist")
    )
    df = pd.concat([df, assist])
    labels = [
        ("parent", "Original"),
        ("retrofit", "Adaptive at evaluation"),
        ("standard", "Standard fine-tune"),
        ("crossover", "Standard + adaptive"),
        ("adaptive", "Adaptive fine-tune"),
        ("assist", "Original + tracker"),
    ]
    colors = [COL[0], "#516a9b", "#485969", "#328775", COL[1], COL[2]]
    img = Image.new("RGB", (1536, 990), PAPER)
    d = ImageDraw.Draw(img)
    txt(
        d,
        44,
        41,
        "CROSS-COUNTRY    /    120 MATCHED STARTS    /    2 WEATHER PANELS",
        19,
        GRAY,
        True,
    )
    txt(d, 43, 96, "Do better climbs translate into more finishes?", 41, INK, True)
    txt(
        d,
        44,
        150,
        "Dots show individual training runs. Bars show the average per 120 starts. Reserve requires at least 300 m throughout.",
        22,
        GRAY,
    )
    cols = [
        (415, "Finishes", "finished", 120),
        (785, "Reserve finishes", "reserve", 120),
        (1155, "Reversals / min", "reversals_min", 16),
    ]
    for start, name, _, _ in cols:
        txt(d, start, 213, name, 23, INK, True)
    for i, (key, label) in enumerate(labels):
        part = df[df.variant == key]
        assert len(part) == (3 if key in ("standard", "crossover", "adaptive") else 1)
        y = 277 + 67 * i
        d.rounded_rectangle((31, y - 30, 1505, y + 30), 9, "white")
        txt(d, 52, y, label, 23, colors[i], True)
        for start, _, metric, limit in cols:
            vals = part[metric]
            width = 250 / limit
            d.rectangle((start, y - 7, start + 250, y + 7), LIGHT)
            d.rectangle((start, y - 7, start + width * vals.mean(), y + 7), colors[i])
            if len(vals) > 1:
                for j, v in enumerate(vals):
                    x = start + width * v
                    h = y + 10 * (j - 1)
                    d.ellipse((x - 5, h - 5, x + 5, h + 5), INK, "white", 1)
            txt(d, start + 267, y, f"{vals.mean():.1f}", 23, INK, True)
    txt(d, 44, 700, "Isolated thermal captures per 40 approaches", 29, INK, True)
    scores = pd.read_csv(REPORT / "tracking-summary.csv")
    for j, r in enumerate([100, 120, 140, 180]):
        x = 447 + j * 270
        txt(d, x, 753, f"{r} m radius", 20, GRAY, True)
    for i, (arm, label, color) in enumerate(
        [("original", "Original", COL[0]), ("tracker", "Lift tracker", COL[2])]
    ):
        y = 807 + i * 57
        txt(d, 51, y, label, 23, color, True)
        for j, r in enumerate([100, 120, 140, 180]):
            v = int(scores[(scores.arm == arm) & (scores.radius == r)].captures.item())
            x = 447 + j * 270
            d.rectangle((x, y - 9, x + 178, y + 9), LIGHT)
            if v:
                d.rectangle((x, y - 9, x + 178 * v / 40, y + 9), color)
            txt(d, x + 191, y, v, 24, INK, True)
    txt(
        d,
        44,
        936,
        "The course tracker limits entry altitude and climb time. The isolated tracker tests centering alone.",
        21,
        GRAY,
    )
    img.save(REPORT / "results.png")


if __name__ == "__main__":
    main()
