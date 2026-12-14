"""Render the task audit from published numerical tables."""

import pandas as pd
from feasibility_flights import REPORT
from PIL import Image, ImageDraw
from roll_replays import txt
from thermal_visuals import BG, BLUE, FAINT, GREY, INK, WHITE

TEAL = "#00735e"
RUST = "#ac4d14"


def draw():
    s = pd.read_csv(REPORT / "selection.csv")
    e = pd.read_csv(REPORT / "effects.csv").query("subset=='all'").set_index("variant")
    ff = pd.read_csv(REPORT / "families.csv")
    d0 = pd.read_csv(REPORT / "cases.csv")
    image = Image.new("RGB", (1460, 914), BG)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, 1460, 103), INK)
    txt(d, 30, 34, "Why does the autonomous pilot finish about half its tasks?", 32, WHITE, True)
    txt(
        d,
        31,
        74,
        "Simulator benchmark    /    Frozen autonomous network    /    Ordered turnpoints and finish required",
        19,
        "#c7dee8",
    )
    for bounds in [(18, 120, 695, 821), (714, 120, 1442, 484), (714, 501, 1442, 821)]:
        d.rectangle(bounds, WHITE)
    txt(d, 38, 151, "Completion by test condition", 24, INK, True)
    txt(d, 38, 184, "Six studies   ·   60 launches per row   ·   identical policy", 17, GREY)
    for j, (panel, label, color) in enumerate(
        [("changing", "Changing", BLUE), ("shifted", "Shifted", RUST)]
    ):
        y = 227 + j * 290
        g = ff[ff.panel == panel].sort_values("finishes", ascending=False)
        txt(d, 38, y, label, 20, color, True)
        txt(d, 666, y, f"{g.finishes.sum()} / 360", 19, color, True, "rm")
        for i, row in enumerate(g.itertuples()):
            t = y + 42 + 37 * i
            txt(d, 38, t, row.condition.capitalize(), 18, INK)
            bar(d, 186, t, 344, row.finishes / 60, color)
            txt(d, 663, t, f"{row.finishes} / 60", 18, INK, True, "rm")
    txt(d, 736, 151, "What changed on the same 120 launches?", 23, INK, True)
    txt(d, 736, 184, "Original and modified cases include every launch.", 17, GREY)
    for i, (k, label) in enumerate(
        [
            ("base", "Original"),
            ("route", "Hybrid + Route"),
            ("short", "40% shorter"),
            ("cues", "Ideal cloud map"),
            ("wide", "50% wider cores"),
            ("short_wide", "Shorter and wider"),
        ]
    ):
        n = d0.finish.sum() if k == "base" else e.loc[k, "finishes"]
        c = BLUE if i == 0 else TEAL
        y = 219 + i * 37
        txt(d, 736, y, label, 18, INK)
        bar(d, 933, y, 361, n / 120, c)
        txt(d, 1415, y, f"{int(n)} / 120", 18, c, True, "rm")
    txt(d, 736, 449, "Wider lift also adds energy to the simulated atmosphere.", 16, GREY)
    txt(d, 736, 534, "What if we selected the best half of offers?", 23, INK, True)
    txt(
        d,
        736,
        566,
        "Retrospective ranking    ·    fit on five studies, evaluated on the sixth",
        17,
        GREY,
    )
    for i, (k, label) in enumerate(
        [("task", "Route only"), ("noisy", "Noisy forecast + route"), ("both", "Known sky + route")]
    ):
        z = s[(s.inputs == k) & (s.kept_pct == 50)].iloc[0]
        y = 615 + i * 46
        txt(d, 736, y, label, 17, INK)
        bar(d, 942, y, 336, z.completion, TEAL)
        txt(d, 1415, y, f"{int(z.finishes)} / 360", 18, TEAL, True, "rm")
    txt(
        d,
        736,
        758,
        "The forecast errors are illustrative. Known sky uses the simulator’s",
        16,
        GREY,
    )
    txt(
        d, 736, 784, "radius, density and wind settings. Skipped offers earn no finishes.", 16, GREY
    )
    txt(
        d,
        29,
        855,
        "The simulator stops below 150 m. It does not record an actual landing site.",
        20,
        INK,
        True,
    )
    txt(
        d,
        29,
        890,
        "A reserve finish requires at least 300 m throughout. See the study tables for reserve outcomes and paired changes.",
        17,
        GREY,
    )
    image.save(REPORT / "assessment.png")


def bar(d, x, y, width, fraction, c):
    d.rectangle((x, y - 7, x + width, y + 7), FAINT)
    if fraction:
        d.rectangle((x, y - 7, x + width * fraction, y + 7), c)
