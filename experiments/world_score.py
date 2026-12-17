"""Score finalists on the locked 2026 test (roadmap step 3). Run once, after the models are frozen.

Usage: world_score.py freeze <chosen.pt> <other seed.pt>...   copy the chosen pilot to models/world and record
                                                             every file hash before the test is opened
       world_score.py run [panel ...]        fly every frozen pilot and the comparison pilots
       world_score.py report                 write docs/world/benchmark.json and benchmark.png from saved flights

The published 2026 flights used the simulator at 7f37c64. `run` refuses to add flights from any other version.
"""

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from world_tools import Classic, Network, by_condition, fly, paired, summary

from soaring_rl.world import fleet, lift
from soaring_rl.world.gliders import NAMES
from soaring_rl.world.policy import load

OUT = fleet.ROOT / "experiments/results/world/test"
DOCS = fleet.ROOT / "docs/world"
HOME = ("florida", "georgia", "texas", "illinois")
PANELS = {
    "main": dict(first=700_000_000, n=4096, regions=HOME),
    "new region": dict(first=710_000_000, n=2048, regions=("kansas",)),
    "new glider": dict(first=720_000_000, n=2048, regions=HOME, gliders=(NAMES.index("Duo Discus"),)),
    "changed simulator": dict(first=730_000_000, n=2048, regions=HOME, shift=1.0),
    "large-eddy sky": dict(first=740_000_000, n=2048, regions=HOME, les=1.0),
}


# The simulator at 7f37c64. frozen.json for the 2026 test predates this check and is itself locked by a later study.
SIMULATOR_2026 = "b9d6905edd1c88fc20ec71a822ac09d4d89a9cd887afe3946bb8c146a2212f3a"


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def simulator():
    """One hash for every simulator source file, whatever the line endings."""
    h = hashlib.sha256()
    for path in sorted((fleet.ROOT / "soaring_rl/world").glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def flights(pilot, panel, est):
    k = dict(PANELS[panel])
    first, n = k.pop("first"), k.pop("n")
    if k.get("les"):
        from world_les import library

        k["volumes"] = library("val")
    return fly(pilot, range(first, first + n), split="test", estimator=est, every=24, **k)


def freeze(paths):
    """The first path is the pilot to ship, chosen on validation days. The rest are its other training seeds."""
    shipped = fleet.ROOT / "models/world/pilot.pt"
    shutil.copy(paths[0], shipped)
    rows = {Path(p).stem: dict(path=p, sha256=digest(p)) for p in sorted(paths)}
    assert digest(shipped) == rows[Path(paths[0]).stem]["sha256"]
    upper = OUT.parent / "pilots/upper-1.pt"
    out = dict(
        at=datetime.now().isoformat(timespec="minutes"), chosen=Path(paths[0]).stem, pilots=rows, lift=digest(lift.MODEL),
        simulator=simulator(),
        upper=dict(path=upper.relative_to(fleet.ROOT).as_posix(), sha256=digest(upper)),
    )  # fmt: skip
    (DOCS / "frozen.json").write_text(json.dumps(out, indent=1))


def run(panels):
    frozen = json.loads((DOCS / "frozen.json").read_text())
    if simulator() != frozen.get("simulator", SIMULATOR_2026):
        raise SystemExit("The simulator changed after the test was frozen. Check out that version to fly these panels.")
    OUT.mkdir(parents=True, exist_ok=True)
    tuned = json.loads((DOCS / "classic.json").read_text())
    pilots = {
        "conventional": lambda: (Classic(tuned["without_map"]["params"], False), None),
        "conventional + lift map": lambda: (Classic(tuned["with_map"]["params"], True), lift.load()),
    }
    assert digest(frozen["upper"]["path"]) == frozen["upper"]["sha256"]
    pilots["sees the true lift"] = lambda: (Network(load(frozen["upper"]["path"])[0]), lift.Perfect())
    for name, row in frozen["pilots"].items():
        assert digest(row["path"]) == row["sha256"], f"{name} changed after it was frozen"
        pilots[name] = lambda p=row["path"]: (Network(load(p)[0]), lift.load())
    assert digest(lift.MODEL) == frozen["lift"], "the lift map changed after it was frozen"
    for panel in panels or PANELS:
        for name, make in pilots.items():
            path = OUT / f"{panel.replace(' ', '-')}--{name.replace(' ', '-')}.csv"
            if path.exists():
                continue
            pilot, est = make()
            d = flights(pilot, panel, est)
            d.to_csv(path, index=False)
            r = summary(d)
            print(panel, "|", name, r.round(1).to_dict(), flush=True)
        if panel == "main" and not (OUT / "main--old-default.csv").exists():
            from world_old import fly_old

            k = dict(PANELS[panel])
            first, n = k.pop("first"), k.pop("n")
            d = fly_old(range(first, first + n), split="test", **k)
            d.to_csv(OUT / "main--old-default.csv", index=False)
            print(panel, "| old default", summary(d).round(1).to_dict(), flush=True)


def report():
    out = {}
    frozen = json.loads((DOCS / "frozen.json").read_text())
    for path in sorted(OUT.glob("*.csv")):
        panel, name = path.stem.split("--")
        d = pd.read_csv(path)
        out.setdefault(panel, {})[name] = json.loads(by_condition(d).round(2).to_json(orient="index"))
        base = OUT / f"{panel}--conventional.csv"
        if name != "conventional" and base.exists():
            b = pd.read_csv(base)
            out[panel][name]["versus conventional"] = {w: [round(q, 2) for q in paired(d, b, w)] for w in ("finish", "reserve")}
            out[panel][name]["versus conventional"] |= {c: [round(q, 2) for q in paired(d[d.condition == c], b[b.condition == c], "finish")] for c in sorted(set(d.condition))}
            both = d.merge(b, on="seed", suffixes=("", "_b")).query("outcome == 1 and outcome_b == 1")
            out[panel][name]["both finished"] = dict(flights=len(both), kmh=round(3600 * both.km.sum() / both.seconds.sum(), 1), conventional=round(3600 * both.km.sum() / both.seconds_b.sum(), 1))
    seeds = {p: [v["all"] for k, v in r.items() if k in frozen["pilots"]] for p, r in out.items()}
    out["across seeds"] = {
        p: {m: [round(float(np.mean([r[m] for r in v])), 2), round(float(np.min([r[m] for r in v])), 2), round(float(np.max([r[m] for r in v])), 2)] for m in v[0]}
        for p, v in seeds.items()
        if v
    }  # fmt: skip
    (DOCS / "benchmark.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["across seeds"], indent=1))


def chart():
    """Finish rates by flying condition and by test panel, shipped pilot against its floor and ceiling."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z, me = json.loads((DOCS / "benchmark.json").read_text()), json.loads((DOCS / "frozen.json").read_text())["chosen"]
    words = dict(blue="Blue, no cloud", streets="Cloud streets", cumulus="Cumulus", highcloud="High cloud", fading="Fading late day", weak="Weak", windy="Windy")
    left = [(words[c], {n: z["main"][n][c]["finish"] for n in ("conventional", me, "sees-the-true-lift")}) for c in words]
    left.sort(key=lambda r: -r[1][me])
    names = {"main": "Same regions, 2026", "new-region": "New region: Kansas", "new-glider": "New glider: Duo Discus", "large-eddy-sky": "Large-eddy sky", "changed-simulator": "Altered simulator"}
    right = [(t, {n: z[p][n]["all"]["finish"] for n in ("conventional", me, "sees-the-true-lift")}) for p, t in names.items()]
    look = {"conventional": ("#8a8a86", "o", "Conventional pilot"), me: ("#2a78d6", "o", "Learned pilot"), "sees-the-true-lift": ("#008300", "D", "Learned pilot shown the true lift")}
    ink, soft = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), facecolor="#fcfcfb", gridspec_kw=dict(width_ratios=(7, 7), wspace=0.42))
    for ax, rows, title in zip(axes, (left, right), ("By flying condition", "By test panel"), strict=True):
        ax.set_facecolor("#fcfcfb")
        for i, (_, v) in enumerate(rows):
            ax.plot([v["conventional"], v["sees-the-true-lift"]], [i, i], color="#dddcd8", lw=2, zorder=1)
            for n, x in v.items():
                ax.scatter(x, i, s=80 if look[n][1] == "o" else 52, color=look[n][0], marker=look[n][1], edgecolor="#fcfcfb", lw=1.5, zorder=3)
            ax.text(v["conventional"] - 2.2, i, f"{v['conventional']:.0f}", ha="right", va="center", color=soft, fontsize=10)
            ax.text(v[me], i - 0.27, f"{v[me]:.0f}", ha="center", va="bottom", color=ink, fontsize=10, weight="bold")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=ink)
        ax.set_ylim(len(rows) - 0.4, -0.75)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], color=soft)
        ax.grid(axis="x", color="#ecebe7", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for q in ax.spines.values():
            q.set_visible(False)
        ax.set_title(title, loc="left", color=ink, fontsize=12, weight="bold")
    marks = [plt.Line2D([], [], color=c, marker=m, ls="", ms=8 if m == "o" else 6.5, label=t) for c, m, t in look.values()]
    fig.legend(handles=marks, loc="upper left", bbox_to_anchor=(0.1, 0.945), ncol=3, frameon=False, labelcolor=soft, handletextpad=0.3)
    fig.suptitle("Tasks finished on the locked 2026 test", x=0.107, y=0.995, ha="left", fontsize=15, weight="bold", color=ink)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.8, bottom=0.08)
    fig.savefig(DOCS / "benchmark.png", dpi=130)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
    else:
        report()
        chart()
