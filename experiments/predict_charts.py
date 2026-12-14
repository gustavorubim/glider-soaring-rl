"""Outcome and diagnostic charts for the predictive study."""

import argparse

import pandas as pd
from PIL import Image, ImageDraw
from predict_data import REPORT
from roll_replays import txt
from thermal_visuals import BG, BLUE, FAINT, GREY, INK, WHITE, dot

NAMES = {
    "baseline": "Autonomous",
    "practice": "Cockpit PPO",
    "solver": "Solver pretraining",
    "predict": "Prediction",
    "combined": "Combined",
}
COLORS = {
    "baseline": BLUE,
    "practice": "#536880",
    "solver": "#ac4d14",
    "predict": "#805095",
    "combined": "#007159",
}


def canvas(title, sub, h):
    image = Image.new("RGB", (1370, h), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 1370, 100), INK)
    txt(d, 25, 33, title, 32, WHITE, True)
    txt(d, 26, 73, sub, 19, "#c9e6ef")
    return image, d


def response():
    df = pd.read_csv(REPORT / "context.csv")
    image, d = canvas(
        "When does the pilot respond to MacCready?",
        "Change in requested speed (m/s)   /   MC 0 to 3 m/s   /   identical flight histories   /   three training seeds",
        675,
    )
    groups = [
        ("cruise", "Straight, 600 m or higher"),
        ("low", "Straight, below 600 m"),
        ("turning", "Bank of 20° or more"),
    ]
    for j, a in enumerate(list(NAMES)[1:]):
        y = 221 + 78 * j
        d.rectangle((12, y - 34, 1357, y + 34), WHITE)
        txt(d, 27, y, NAMES[a], 21, COLORS[a], True)
    for i, (k, title) in enumerate(groups):
        g = df[df.regime == k]
        x = 274 + 364 * i
        txt(d, x, 135, title, 20, INK, True)
        txt(d, x, 162, f"{g.n.iloc[0]:,} frames", 16, GREY)
        for j, a in enumerate(list(NAMES)[1:]):
            vals = g[g.arm == a].change
            y = 221 + 78 * j
            d.line((x, y, x + 220, y), FAINT, 2)
            d.rectangle((x, y - 6, x + max(0, vals.mean() * 130), y + 6), COLORS[a])
            for n, v in enumerate(vals):
                dot(d, (x + 130 * v, y + (n - 1) * 13), COLORS[a], 6)
            txt(d, x + 238, y, f"{vals.mean():+.3f}", 21, COLORS[a], True)
    txt(
        d,
        26,
        531,
        "Dots show each training seed. Bars and numbers show the average signed response. The same scale applies to every column.",
        18,
        INK,
        True,
    )
    txt(
        d,
        26,
        575,
        "Only the first column received a solver speed target. The trained response carries over to lower altitudes and nearly disappears in turns.",
        18,
        GREY,
    )
    txt(
        d,
        26,
        620,
        "24 held-out simulation flights   /   5-second samples   /   straight means less than 10° bank   /   valid instrument readings only",
        17,
        GREY,
    )
    image.save(REPORT / "response.png")


def comparison():
    df = pd.read_csv(REPORT / "overall.csv").set_index("arm")
    cases = pd.read_csv(REPORT / "per-seed.csv")
    pairs = (
        pd.read_csv(REPORT / "pairs.csv")
        .query("panel=='all' and reference=='baseline'")
        .set_index("arm")
    )
    selected = (
        pd.read_csv(REPORT / "validation-summary.csv")
        .query("arm!='practice' and arm!='baseline'")
        .sort_values(["cost", "reserve", "arm"], ascending=[True, False, True])
        .iloc[0]
        .arm
    )
    image, d = canvas(
        "Can prediction and solver training improve a cross-country flight?",
        "120 new courses   /   identical starts   /   three training seeds per method   /   independent physical scoring",
        714,
    )
    for x, k, sub in [
        (25, "Pilot", ""),
        (282, "Finishes", "per 120"),
        (643, "Reserve", "per 120"),
        (790, "Cost", "lower wins"),
        (944, "Elapsed", "shared tasks"),
        (1113, "Circling", "shared tasks"),
    ]:
        txt(d, x, 136, k, 21, INK, True)
        txt(d, x, 163, sub, 17, GREY)
    lo = cases.finishes.min() - 2
    hi = cases.finishes.max() + 2

    def pos(v):
        return 282 + 237 * (v - lo) / (hi - lo)

    for j, (arm, name) in enumerate(NAMES.items()):
        y = 214 + j * 68
        color = COLORS[arm]
        d.rectangle((12, y - 29, 1357, y + 29), "#d8eee8" if arm == selected else WHITE)
        txt(d, 26, y, name, 21, color, True)
        vals = cases[cases.arm == arm].finishes
        d.line((282, y, 519, y), FAINT, 2)
        ref = pos(df.loc["baseline", "finishes"])
        d.line((ref, y - 25, ref, y + 25), "#91aec8", 2)
        d.line((pos(vals.min()), y, pos(vals.max()), y), color, 3)
        for k, v in enumerate(vals):
            dot(d, (pos(v), y + 10 * (k - (len(vals) - 1) / 2)), color, 7)
        txt(d, 541, y, f"{vals.mean():.1f}", 21, color, True)
        g = df.loc[arm]
        txt(d, 643, y, f"{120 * g.reserve / g.starts:.1f}", 21, INK)
        txt(d, 790, y, f"{100 * g.cost:.2f}%", 21, INK)
        if arm != "baseline":
            r = pairs.loc[arm]
            txt(d, 944, y, f"{(r.time_ratio - 1) * 100:+.1f}%", 21, color, True)
            txt(d, 1113, y, f"{r.circle_min:+.2f} min", 21, color, True)
        else:
            txt(d, 944, y, "Reference", 18, GREY)
            txt(d, 1113, y, "Reference", 18, GREY)
    txt(d, 282, 532, str(lo), 16, GREY)
    txt(d, 519, 532, str(hi), 16, GREY, False, "rm")
    txt(
        d,
        27,
        577,
        "The shaded row is the validation pick. Dots show individual seeds. The blue vertical line marks the packaged pilot.",
        18,
        INK,
        True,
    )
    txt(
        d,
        27,
        618,
        "Reserve counts finishes at or above 300 m throughout. Cost charges the fraction of the deadline used, or 100% for a failure.",
        18,
        GREY,
    )
    txt(
        d,
        27,
        659,
        "Elapsed time and circling compare only tasks both pilots finished. Negative values mean less time than the autonomous pilot.",
        18,
        GREY,
    )
    image.save(REPORT / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    response()
    if not args.probe_only:
        comparison()
