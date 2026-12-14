"""Evaluate the observer on identical indicated feeds. Truth enters scoring only."""

import json
import math

import numpy as np
import pandas as pd
from cockpit_eval import launches, policy
from cockpit_train import REPORT, make_vec, study
from cockpit_uncertainty import Advanced
from PIL import Image, ImageDraw
from roll_replays import txt
from thermal_visuals import BG, FAINT, GREY, INK, WHITE

COLORS = ["#a95630", "#27518c", "#007869"]
FIELDS = ["reported", "fused", "ekf"]


def collect(case, actor):
    sky, family, level, seed, _ = case
    env = make_vec("visual", level, sky)
    panel = env.venv.venv.envs[0].env
    observer = Advanced(True)
    rows = []
    try:
        env.seed(seed)
        obs = env.reset()
        for i in range(1200):
            feed = panel.pipeline
            observer.observe(feed.fix)
            k = observer.filter
            if i >= 30 and k.ready(i) and "wind" in observer.valid:
                # Both filters receive the same indicated observations. The physical
                # wind stored with the current velocity is used only here, never as input.
                s = panel.unwrapped.state
                x, y = observer.valid["wind"]
                actual = complex(s.wind_x, s.wind_y)
                calc = observer.display
                residual = np.array([s.wind_x - k.e, s.wind_y - k.n])
                rows.append(
                    dict(
                        seed=seed,
                        panel=sky,
                        family=family,
                        tick=i,
                        reported=abs(complex(x, y) - actual),
                        fused=abs(feed.box.wind - actual),
                        ekf=abs(complex(k.e, k.n) - actual),
                        inside=int(residual @ np.linalg.solve(k.p[:2, :2], residual) <= 5.991),
                        scale=k.scale,
                        mc=calc["mc"],
                        stf=calc["stf"],
                        robust=calc["robust"],
                    )
                )
            obs, _, done, _ = env.step(actor.predict(obs, deterministic=True)[0])
            if done[0]:
                break
    finally:
        env.close()
    return pd.DataFrame(rows)


def rmse(g):
    return {k: math.sqrt(np.mean(g[k] ** 2)) for k in FIELDS}


def chart(df):
    im = Image.new("RGB", (1330, 690), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1330, 95), INK)
    txt(d, 24, 31, "How well can the pilot estimate local wind?", 30, WHITE, True)
    txt(
        d,
        25,
        70,
        "12 matched flight segments    /    first 20 minutes at most    /    only times with all three readings    /    error in m/s",
        18,
        "#cbe7eb",
    )
    summary = rmse(df)
    for j, (k, label, color) in enumerate(
        zip(FIELDS, ["Reported wind", "Existing cockpit fusion", "Wind EKF"], COLORS, strict=True)
    ):
        x = 15 + 437 * j
        d.rectangle((x, 113, x + 425, 212), WHITE)
        txt(d, x + 18, 139, label, 19, GREY)
        txt(d, x + 18, 180, f"{summary[k]:.3f} m/s", 26, color, True)
    d.rectangle((15, 229, 1314, 592), WHITE)
    txt(d, 35, 255, "Vector RMSE by course", 19, INK, True)
    table = [(s, g.panel.iloc[0], rmse(g)) for s, g in df.groupby("seed")]
    upper = math.ceil(max(max(r.values()) for _, _, r in table) * 2) / 2

    def y(v):
        return 521 - 230 * v / upper

    for v in np.linspace(0, upper, 5):
        d.line((75, y(v), 1290, y(v)), FAINT, 1)
        txt(d, 60, y(v), f"{v:.2f}", 14, GREY, False, "rm")
    for i, (seed, panel, row) in enumerate(table):
        x = 119 + 101 * i
        for j, k in enumerate(FIELDS):
            a = x + 18 * (j - 1)
            d.rectangle((a - 7, y(row[k]), a + 7, y(0)), COLORS[j])
        txt(d, x, 544, str(seed), 13, INK, False, "mm")
        if i in (2, 8):
            txt(d, x + 52, 573, panel.capitalize(), 16, GREY, True, "mm")
    txt(
        d,
        23,
        623,
        "The sensors and both estimators follow the same frozen pilot. The score uses the wind that acted on each simulated aircraft state.",
        17,
        INK,
    )
    txt(
        d,
        23,
        657,
        f"The EKF’s nominal 95% ellipse covered {100 * df.inside.mean():.1f}% of matched samples. Samples within a flight are correlated.",
        17,
        GREY,
    )
    im.save(REPORT / "wind-estimation.png")


if __name__ == "__main__":
    study.B.one_thread()
    pick = json.loads((REPORT / "selection.json").read_text())
    actor = policy("visual", pick["representatives"]["visual"])
    df = pd.concat([collect(c, actor) for c in launches("stress")], ignore_index=True)
    assert df.seed.nunique() == 12
    table = []
    for sample, g in [("all", df), *df.groupby("seed")]:
        table.append(
            dict(
                sample=sample,
                seconds=len(g),
                **rmse(g),
                coverage=g.inside.mean(),
                mean_scale=g.scale.mean(),
                mean_speed_change=(g.robust - g.stf).mean(),
                abs_speed_change=(g.robust - g.stf).abs().mean(),
            )
        )
    pd.DataFrame(table).to_csv(REPORT / "wind-errors.csv", index=False)
    df[df.tick % 5 == 0].to_csv(REPORT / "wind-samples.csv", index=False)
    print(table[0])
    chart(df)
