"""Context for the sealed test, added after it was scored: the conventional pilot, each flying condition and a chart.

Usage: world_sense_context.py fly      fly the conventional pilot on the sealed tasks
       world_sense_context.py write    save sealed-context.json and sealed.png
"""

import argparse
import json

import numpy as np
import pandas as pd
import world_sense as W
import world_sense_report as R
import world_sense_sealed as X
import world_sense_study as S
from world_les import library

from soaring_rl.world import fleet
from soaring_rl.world import flight as f

FLIGHTS, OURS = S.OUT / "context-sealed", S.OUT / "flights-sealed"
TITLES = {
    "normal": "Normal",
    "rough16": "1.6 times turbulence",
    "rough-normal": "2.5 times turbulence",
    "les": "Large-eddy skies",
    "calm-stress": "Altered, normal turbulence",
    "stress": "Altered (stress)",
}


def fly():
    fleet.Book._cache = fleet.Book(X.ARCHIVE)
    fleet._STARTS.clear()
    FLIGHTS.mkdir(parents=True, exist_ok=True)
    for panel in X.PANELS:
        path = FLIGHTS / f"{panel}--classic.csv"
        if path.exists():
            continue
        kw = S.world("control") | S.PANELS[panel]
        if panel == "les":
            kw["volumes"] = library("val")
        W.fly(W.Rules(), range(X.FIRST, X.FIRST + X.COUNT), split="sensing", **kw).to_csv(path, index=False)
        print(panel, flush=True)


def by(mine, base, key):
    """Finish rates and their difference for each value of `key`, resampling days and training seeds."""
    out = {}
    for name in sorted(mine[0].frame[key].unique()):
        rows = (mine[0].frame[key] == name).to_numpy()
        d = np.stack([R.delta(a, b)[rows, :1] for a, b in zip(mine, base, strict=True)])
        days = np.unique(mine[0].day[rows], return_inverse=True)[1]
        before, after = (float(np.mean([x.values[rows, 0].mean() for x in arm])) for arm in (base, mine))
        out[name] = dict(tasks=int(rows.sum()), wide=before, learned=after, change=R.interval(d, days)[0])
    return out


def write():
    D = {(p, a): [R.flights(pd.read_csv(OURS / f"{p}--{a}-{s}.csv"), f) for s in S.SEEDS] for p in X.PANELS for a in ("wide", "learned")}
    rules = {p: R.flights(pd.read_csv(FLIGHTS / f"{p}--classic.csv"), f) for p in X.PANELS}
    n = len(S.SEEDS)
    r = dict(
        conventional={p: R.level(rules[p]) for p in X.PANELS},
        against_conventional={p: R.change([(a, rules[p]) for a in D[p, "learned"]]) for p in X.PANELS},
        score_against_conventional=R.score_change([[D[p, "learned"][i] for p in R.MAIN] for i in range(n)], [[rules[p] for p in R.MAIN]] * n)[0],
        packaged={p: R.level(D[p, "learned"][S.SEEDS.index(4)]) for p in X.PANELS},
        groups={p: {k: by(D[p, "learned"], D[p, "wide"], k) for k in ("condition", "region", "glider")} for p in ("normal", "rough16")},
        region_days=len(np.unique(rules["normal"].day)),
    )
    (R.DOCS / "sealed-context.json").write_text(json.dumps(r, indent=1) + "\n")
    return r


def plot(r):
    sealed = json.loads((R.DOCS / "sealed.json").read_text())["levels"]
    levels = {"Conventional pilot": r["conventional"], "Previous default (wide)": sealed["wide"], "Learned centre": sealed["learned"]}
    fig, (ax,) = R.canvas(
        "The learned centre finishes more tasks in every kind of air",
        "Tasks finished on 2022 forecast days no pilot had flown. The two learned pilots are averages of five training runs.",
        "4,096 tasks per test over 85 region-days in six states. The conventional pilot was flown after the locked comparison.",
        6.4,
        columns=1,
        left=0.21,
    )  # fmt: skip
    y = np.arange(len(TITLES))[::-1]
    for (name, lv), color in zip(levels.items(), ("#8795a3", R.ORANGE, R.TEAL), strict=True):
        ax.scatter([lv[p]["finish"] for p in TITLES], y, s=95, color=color, label=name, zorder=3, edgecolor="white", linewidth=1.5)
    for p, i in zip(TITLES, y, strict=True):
        ends = [lv[p]["finish"] for lv in levels.values()]
        ax.plot([min(ends), max(ends)], [i, i], color=R.GRID, lw=3, zorder=1)
        ax.text(max(ends) + 1.4, i, f"{ends[-1]:.1f}%", va="center", color=R.INK, fontweight="bold")
        ax.text(min(ends) - 1.4, i, f"{ends[0]:.1f}%", va="center", ha="right", color=R.GRAY)
    ax.set_yticks(y, TITLES.values())
    ax.set(xlim=(0, 100), ylim=(-0.6, len(TITLES) - 0.4), xlabel="Tasks finished (%)")
    ax.legend(loc="lower right", frameon=False)
    R.save(fig, R.DOCS, "sealed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fly", "write"))
    if p.parse_args().stage == "fly":
        fly()
    else:
        plot(write())
