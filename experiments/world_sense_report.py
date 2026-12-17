"""Summarise the sensing study's flights and draw its charts.

Usage: world_sense_report.py table    print every arm flown so far against its control
       world_sense_report.py write    save results.json and scores.csv in docs/world/sensing
       world_sense_report.py plot     draw the charts from results.json

A flight file counts only when all 4,096 rows are there. An arm's training seed counts once its four main panels are complete.
"""

import argparse
import functools
import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

DOCS = Path(__file__).resolve().parents[1] / "docs/world/sensing"
COUNT, DRAWS = 4096, 4000
SCENARIO = ["seed", "day", "hour", "region", "glider", "km", "limit", "condition", "les", "elev"]
LEVELS = ["finish", "reserve", "field", "no_field", "timeout"]
RATES = slice(0, len(LEVELS))
NAMES = LEVELS + ["speed", "circle"]
MAIN = ("normal", "rough-normal", "calm-stress", "stress")
GROUPS = {
    "Centring": ("filter", "learned"),
    "Other gliders": ("mates",),
    "Pace": ("pace12", "pace20", "pace32"),
    "Memory": ("grouped", "window", "former", "gru", "xl"),
    "Lift information": ("info-2km", "info-5km", "info-10km", "info-now", "info-ahead", "info-5min", "info-10min", "info-20min"),
}
REFERENCES = ("control", "grouped", "info-none", "wide")


def control(arm):
    if arm in ("control", "info-none"):
        return None
    return "grouped" if arm in ("gru", "xl") else "info-none" if arm.startswith("info-") else "control"


# Reading


def read(path, first, used):
    """One flight file as (tasks, day, values), or None if it is missing or half written. Values follow NAMES."""
    from soaring_rl.world import flight as f

    if not path.exists():
        return None
    raw = path.read_bytes()
    if raw.count(b"\n") != COUNT + 1 or not raw.endswith(b"\n"):
        return None
    d = pd.read_csv(io.BytesIO(raw))
    if d.seed.tolist() != list(range(first, first + COUNT)):
        raise ValueError(f"Unexpected flight seeds in {path}")
    used[f"{path.parent.name}/{path.name}"] = hashlib.sha256(raw).hexdigest()
    return flights(d, f)


def flights(d, f):
    ok = d.outcome == f.FINISHED
    rates = [ok, ok & (d.low >= f.RESERVE), d.outcome == f.FIELD, d.outcome == f.CRASHED, d.outcome == f.TIMEOUT]
    values = np.column_stack([*(100.0 * x for x in rates), 3600 * d.km / d.seconds, d.circle_s / 60])
    tasks = pd.util.hash_pandas_object(d[SCENARIO], index=False).to_numpy()
    day = pd.factorize(d.day.astype(str) + d.region, sort=True)[0]  # sorted, like np.unique in compare
    return SimpleNamespace(tasks=tasks, day=day, values=values, frame=d)


def level(d):
    """Rates in percent. Speed (km/h) and circling time (min) are over this pilot's own finishes."""
    own = d.values[d.values[:, 0] > 0].mean(0)
    return dict(zip(NAMES, [*d.values[:, RATES].mean(0).tolist(), *own[len(LEVELS) :].tolist()], strict=True))


def average(levels):
    return {k: float(np.mean([x[k] for x in levels])) for k in levels[0]}


# Bootstrap


@functools.lru_cache
def resamples(days, seeds):
    """How often each region-day and training seed is drawn. Same random stream as world_transfer_report.compare."""
    rng = np.random.default_rng(73091)
    d = rng.multinomial(days, np.full(days, 1 / days), size=DRAWS).astype(float)
    return d, rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=DRAWS) / seeds


def interval(deltas, ids):
    """Mean and 95% interval per column. `deltas` is seeds x flights x columns, with blanks left out. `ids` is each flight's day."""
    days, seeds = resamples(ids.max() + 1, len(deltas))
    known = np.isfinite(deltas)
    filled = np.where(known, deltas, 0.0)
    order = np.argsort(ids, kind="stable")
    cuts = np.flatnonzero(np.diff(ids[order], prepend=-1))
    sums = np.add.reduceat(filled[:, order], cuts, axis=1)
    counts = np.add.reduceat(known[:, order].astype(float), cuts, axis=1)
    sims = (days @ sums) / (days @ counts)  # seeds x draws x columns
    low, high = np.percentile(np.einsum("bi,ibm->bm", seeds, sims), [2.5, 97.5], axis=0)
    mean = (filled.sum(1) / known.sum(1)).mean(0)
    return [[float(v) for v in x] for x in zip(mean, low, high, strict=True)]


def delta(a, b):
    """Flight-by-flight change in points, plus speed and circling on tasks both finished."""
    if (a.tasks != b.tasks).any():
        raise ValueError("The two pilots flew different tasks")
    out = a.values - b.values
    out[(a.values[:, 0] == 0) | (b.values[:, 0] == 0), len(LEVELS) :] = np.nan
    return out


def change(pairs):
    return dict(zip(NAMES, interval(np.stack([delta(a, b) for a, b in pairs]), pairs[0][0].day), strict=True))


def score_change(mine, base):
    """Both arguments hold one list per training seed, with that seed's flights on each main panel."""
    ids = mine[0][0].day
    if any((d.day != ids).any() for panels in mine for d in panels):
        raise ValueError("A flight seed has different days on different panels")
    per_flight = np.stack([np.mean([delta(a, b)[:, 0] for a, b in zip(x, y, strict=True)], 0) for x, y in zip(mine, base, strict=True)])
    return interval(per_flight[:, :, None], ids)[0], per_flight.mean(1).tolist()


# Pass rule


def judge(arm, c):
    """The design's pass rule: True or False with the reason, or None for arms that only serve as a reference."""
    if arm in REFERENCES:
        return None, "reference"
    if arm.startswith("info-"):
        return None, "measures information, proposes no pilot"
    score, panels = c["score"], c["panels"]
    bad = []
    if arm.startswith("pace"):
        speed = panels["normal"]["speed"]
        if speed[0] < 1:
            bad.append(f"speed {speed[0]:+.2f} km/h is below +1")
        if speed[1] <= 0:
            bad.append("speed interval reaches zero")
        if score[0] < -0.5:
            bad.append(f"score {score[0]:+.2f} is below -0.5")
        good = f"speed {speed[0]:+.2f} km/h, score {score[0]:+.2f}"
    else:
        if score[1] <= 0:
            bad.append("score interval reaches zero" if score[2] >= 0 else "score is lower")
        bad += [f"{p} loses {-panels[p]['finish'][0]:.2f}" for p in MAIN if panels[p]["finish"][0] < -1]
        bad += [f"{p} field misses {panels[p]['no_field'][0]:+.2f}" for p in MAIN if panels[p]["no_field"][0] > 0.25]
        good = f"score {score[0]:+.2f}, no panel or field-miss limit broken"
    return not bad, "; ".join(bad) or good


# The two sets of flights


def arms(root, million, used):
    import world_sense_study as S

    first = million * 1_000_000
    folder = root / f"flights-{million}"
    extra = [p for p in S.PANELS if p not in MAIN]
    flown = {p.stem.split("--")[1].rsplit("-", 1)[0] for p in folder.glob("*--*.csv")}
    # The whole list of arms is due on the 956 seeds. Elsewhere only the finalists fly.
    names = [k for k in S.ARMS if million == 956 or k in flown] + sorted(flown - set(S.ARMS))
    done, missing, rows = {}, [], []
    for arm in names:
        absent = {}
        for s in S.SEEDS:
            paths = {p: folder / f"{p}--{arm}-{s}.csv" for p in S.PANELS}
            got = {p: d for p, path in paths.items() if (d := read(path, first, used)) is not None}
            gone = [p for p, path in paths.items() if p not in got and (p in MAIN or path.exists())]
            # Seeds 3 and 5 are flown only for arms that pass the first screen.
            if gone and (got or any(x.exists() for x in paths.values()) or (arm in S.ARMS and s in S.SEEDS[:3])):
                absent.setdefault("all main panels" if gone == list(MAIN) else ", ".join(gone), []).append(str(s))
            rows += [dict(panel=p, arm=arm, seed=s, **level(d)) for p, d in got.items()]
            if all(p in got for p in MAIN):
                done.setdefault(arm, {})[s] = got
        missing += [f"{arm} seed {', '.join(v)}: {k}" for k, v in absent.items()]
    out = {}
    for arm, mine in done.items():
        # An extra panel is reported once every complete seed has flown it.
        panels = [*MAIN, *(p for p in extra if all(p in d for d in mine.values()))]
        levels = {p: average([level(d[p]) for d in mine.values()]) for p in panels}
        row = dict(seeds=list(mine), score=float(np.mean([levels[p]["finish"] for p in MAIN])), panels=levels)
        base = done.get(control(arm), {})
        shared = [s for s in mine if s in base]
        row["control"] = control(arm)
        if shared:
            total, by_seed = score_change([[mine[s][p] for p in MAIN] for s in shared], [[base[s][p] for p in MAIN] for s in shared])
            c = dict(seeds=shared, score=total, score_by_seed=dict(zip(map(str, shared), by_seed, strict=True)), panels={})
            for p in panels:
                # Traffic panels are ordinary skies, so a control that hears nobody is the same there as on normal.
                q = "normal" if p in ("same-task", "other-task", "alone") and any(p not in base[s] for s in shared) else p
                if all(q in base[s] for s in shared):
                    c["panels"][p] = change([(mine[s][p], base[s][q]) for s in shared])
            ok, why = judge(arm, c)
            row |= dict(change=c, passed=ok, reason=why)
        out[arm] = row
    return out, missing, rows


def centring(root, used):
    """Each centring setting against today's filter with the same unchanged pilot."""
    import world_sense_centre as C

    done, missing, out = {}, [], []
    for path in sorted((root / "tune").glob("*--*.csv")):
        m = re.fullmatch(r"(.+)--(.+)-(\d+)", path.stem)
        d = read(path, C.FIRST, used) if m else None
        if d is None:
            missing.append(f"tune/{path.name} (incomplete or unknown name)")
        else:
            done.setdefault((m[1], m[2]), {})[int(m[3])] = d
    for panel in C.PANELS:
        # The sweep flies normal and rough-normal unless told otherwise.
        started = panel in ("normal", "rough-normal") or any(p == panel for p, _ in done)
        absent = [k for k in C.SETTINGS if started and (panel, k) not in done]
        if absent:
            missing.append(f"tune {panel}: " + ", ".join(absent))
        base = done.get((panel, "today"), {})
        for name in C.SETTINGS:
            mine = done.get((panel, name), {})
            shared = [s for s in mine if s in base]
            if shared:
                levels = average([{**level(mine[s]), "circling_lift": mine[s].frame.circling_lift[0]} for s in shared])
                out.append(dict(panel=panel, setting=name, seeds=shared, level=levels, change=change([(mine[s], base[s]) for s in shared])))
    return out, missing


# Output


def span(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def show(r):
    if not r["arms"]:
        print("No arm has a complete training seed yet")
    for arm, row in r["arms"].items():
        print(f"\n{arm}  seeds {row['seeds']}  score {row['score']:.2f}")
        c = row.get("change", {})
        table = []
        for p, v in row["panels"].items():
            line = dict(panel=p, finish=f"{v['finish']:.2f}", reserve=f"{v['reserve']:.2f}", missed=f"{v['no_field']:.2f}", speed=f"{v['speed']:.1f}")
            if d := c.get("panels", {}).get(p):
                line |= {"finish change": span(d["finish"]), "reserve change": span(d["reserve"]), "missed change": span(d["no_field"])}
            table.append(line)
        print(pd.DataFrame(table).fillna("").to_string(index=False))
        if c:
            print(f"against {row['control']} on seeds {c['seeds']}: score {span(c['score'])}, normal speed {span(c['panels']['normal']['speed'])} km/h")
            early = "" if len(c["seeds"]) >= 3 else f" (early, {len(c['seeds'])} of 3 seeds)"
            print({True: "PASS", False: "FAIL", None: "NOT JUDGED"}[row["passed"]] + early + ": " + row["reason"])
        elif row["control"]:
            print(f"no complete {row['control']} seed to compare with yet")
    if r["centring"]:
        print("\nCentring sweep, change against today's filter")
        print(pd.DataFrame([
            dict(panel=x["panel"], setting=x["setting"], seeds=len(x["seeds"]), finish=f"{x['level']['finish']:.2f}", change=span(x["change"]["finish"]),
                 speed=span(x["change"]["speed"]), circling_lift=f"{x['level']['circling_lift']:.3f}")
            for x in r["centring"]]).to_string(index=False))  # fmt: skip
    if r["missing"]:
        print("\nMissing or incomplete\n  " + "\n  ".join(r["missing"]))


def results(root, million):
    used = {}
    flown, gone, rows = arms(root, million, used)
    sweep, absent = centring(root, used) if million == 956 else ([], [])
    r = dict(first=million * 1_000_000, count=COUNT, draws=DRAWS, arms=flown, centring=sweep, missing=gone + absent, csv=used)
    return r, rows


def suffix(million):
    return "" if million == 956 else f"-{million}"


# Charts

INK, GRAY, GRID, TEAL, ORANGE = "#142e44", "#52677a", "#dee7ec", "#00756d", "#b64b23"
LABELS = {
    "filter": "Better filter",
    "learned": "Learned centre",
    "both": "Learned centre and filter",
    "mates": "Hears three gliders",
    "pace12": "Finish bonus 12",
    "pace20": "Finish bonus 20",
    "pace32": "Finish bonus 32",
    "grouped": "Grouped batches only",
    "window": "Window",
    "former": "Transformer",
    "gru": "Recurrent (GRU)*",
    "xl": "Transformer-XL*",
    "info-2km": "True within about 1 km",
    "info-5km": "True within 5 km",
    "info-10km": "True within 10 km",
    "info-now": "Whole square now",
    "info-ahead": "Now and 10 min ahead",
    "info-5min": "5 min old",
    "info-10min": "10 min old",
    "info-20min": "20 min old",
}
SETTING_LABELS = {
    "true": "True centre, no filter",
    "true-filter": "True centre and filter",
    "learned": "Network 1, no filter",
    "learned-filter": "Network 1 and filter",
    "map": "Network 2, no filter",
    "map-filter": "Network 2 and filter",
    "map-miss1": "Network 2, error noise",
    "map20-miss1": "Network 2, hold 0.2",
    "map50-miss1": "Network 2, hold 0.5*",
}


def setting_label(name):
    """"noise1.5-lag3" becomes "Noise 1.5, delay 3 s"."""
    words = {"noise": "noise {}", "lag": "delay {} s", "miss": "error noise x{}", "jump": "jump noise x{}"}
    if name in SETTING_LABELS:
        return SETTING_LABELS[name]
    parts = [re.fullmatch(r"([a-z]+)([\d.]+)", x) for x in name.split("-")]
    if not all(m and m[1] in words for m in parts):
        return name
    text = ", ".join(words[m[1]].format(f"{float(m[2]):g}") for m in parts)
    text = text[0].upper() + text[1:]
    return text if len(text) < 26 else ",\n".join(text.rsplit(", ", 1))


def canvas(title, subtitle, footnote, height, columns=2, **margins):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": GRAY, "ytick.color": INK})
    fig, axes = plt.subplots(1, columns, figsize=(13, height), squeeze=False)
    # Headings and footnotes keep the same distance from the edges at any height.
    fig.subplots_adjust(top=1 - 1.8 / height, bottom=1.25 / height, **margins)
    fig.text(0.04, 1 - 0.56 / height, title, weight="bold", fontsize=19)
    fig.text(0.04, 1 - 0.96 / height, subtitle, color=GRAY)
    fig.text(0.04, 0.3 / height, footnote, color=GRAY, fontsize=10)
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
    return fig, axes[0]


def save(fig, docs, name):
    fig.savefig(docs / f"{name}.png", dpi=128)
    print("drew", docs / f"{name}.png")


def whiskers(ax, entries, color, title, label):
    """Horizontal intervals, one per row. An entry without values is a group heading."""
    ax.set_title(title, fontsize=13, weight="bold", pad=16, loc="left", color=INK)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks(range(len(entries)), [k for k, _ in entries])
    for i, (tick, (_, v)) in enumerate(zip(ax.get_yticklabels(), entries, strict=True)):
        if v is None:
            tick.set(weight="bold", color=GRAY)
            continue
        ax.plot(v[1:], [i, i], color=color, lw=2)
        ax.scatter(v[0], i, s=76, edgecolor="white", zorder=5, color=color)
        ax.text(1.035, i, f"{v[0]:+.2f}", va="center", color=color, weight="bold", transform=ax.get_yaxis_transform())
    ax.set_ylim(len(entries) - 0.5, -0.5)
    ax.margins(x=0.08)
    ax.set_xlabel(label, color=GRAY, labelpad=11)


def seeds_note(rows):
    n = sorted({len(x["change"]["seeds"]) for x in rows})
    return f"{n[0]} training seeds" if len(n) == 1 and n[0] > 1 else "1 training seed" if n == [1] else f"{n[0]} to {n[-1]} training seeds"


def plot_scores(r, docs):
    done = {k: v for k, v in r["arms"].items() if "change" in v and k != "wide"}
    info = [(LABELS[k], done[k]["change"]["score"]) for k in GROUPS["Lift information"] if k in done]
    known = {k for g in GROUPS.values() for k in g}
    groups = {**{k: v for k, v in GROUPS.items() if k != "Lift information"}, "Combination": [k for k in done if k not in known]}
    pilots = []
    for name, members in groups.items():
        rows = [(LABELS.get(k, k), done[k]["change"]["score"]) for k in members if k in done]
        pilots += [(name, None), *rows] if rows else []
    sides = [(rows, *rest) for rows, *rest in ((pilots, TEAL, "Changes to the pilot"), (info, ORANGE, "True lift information")) if rows]
    if not sides:
        return print("no finished arms to draw")
    fig, axes = canvas(
        "How each change moved the score",
        "Score is the mean finish rate over four panels. Whiskers show 95% paired intervals. The two sides use different scales.",
        f"Left: against the control without the change (* against grouped batches). Right: against our lift map alone. {seeds_note(done.values())}.",
        3.4 + 0.42 * max(len(s[0]) for s in sides), len(sides), left=0.18, right=0.914, wspace=0.82,
    )  # fmt: skip
    for ax, (rows, color, title) in zip(axes, sides, strict=True):
        whiskers(ax, rows, color, title, "Change in score, percentage points")
    save(fig, docs, "scores")


def plot_information(r, docs):
    from matplotlib.lines import Line2D

    a = r["arms"]
    if "info-none" not in a or "info-now" not in a:
        return print("skipped the information chart: it needs info-none and info-now")
    fig, axes = canvas(
        "What is true lift information worth?",
        "The pilot sees the true lift near the glider (left) or over the whole 24 km square, but late (right).",
        "Whiskers show the 95% paired interval of the change from our lift map alone. Open marks add the lift 10 minutes ahead.",
        7.2, left=0.08, right=0.97, wspace=0.18,
    )  # fmt: skip
    sides = (
        ("Finish by radius of true lift", [(1, "info-2km"), (5, "info-5km"), (10, "info-10km")], "Radius, km"),
        ("Finish by age of true lift", [(0, "info-now"), (5, "info-5min"), (10, "info-10min"), (20, "info-20min")], "Age, minutes"),
    )
    looks = (("normal", "Normal", TEAL, "o"), ("rough-normal", "2.5 times turbulence", ORANGE, "s"))
    for ax, (title, points, label) in zip(axes, sides, strict=True):
        ax.set_title(title, fontsize=13, weight="bold", pad=16, loc="left", color=INK)
        ax.grid(axis="y", color=GRID)
        for panel, _, color, mark in looks:
            for arm, dash in (("info-none", "--"), ("info-now", ":")):
                ax.axhline(a[arm]["panels"][panel]["finish"], color=color, ls=dash, lw=1.4)
            shown = [(x, a[k]) for x, k in points if "change" in a.get(k, {})]
            if label.startswith("Age") and "change" in a.get("info-ahead", {}):
                shown.insert(0, (-5, a["info-ahead"]))
            for x, row in shown:
                y, v = row["panels"][panel]["finish"], row["change"]["panels"][panel]["finish"]
                ax.plot([x, x], [y + v[1] - v[0], y + v[2] - v[0]], color=color, lw=2)
                face, edge = ("white", color) if x < 0 else (color, "white")
                ax.scatter(x, y, s=76, marker=mark, color=face, edgecolor=edge, linewidth=1.5, zorder=5)
            line = [(x, row["panels"][panel]["finish"]) for x, row in shown if x >= 0]
            ax.plot([x for x, _ in line], [y for _, y in line], color=color, lw=2)
        ticks = [x for x, _ in points]
        ax.set_xticks([-5, *ticks] if label.startswith("Age") else ticks, ["Now and\n10 ahead", *ticks] if label.startswith("Age") else ticks)
        ax.margins(x=0.06, y=0.08)
        ax.set_xlabel(label, color=GRAY, labelpad=11)
        ax.set_ylabel("Finished, %", color=GRAY)
    low, high = min(ax.get_ylim()[0] for ax in axes), max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)
    keys = [Line2D([], [], color=c, marker=m, lw=2, ms=8, markeredgecolor="white", label=name) for _, name, c, m in looks]
    keys += [Line2D([], [], color=GRAY, ls=s, lw=1.4, label=name) for s, name in (("--", "Our lift map alone"), (":", "Whole true square now"))]
    fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(0.032, 0.785), ncols=4, frameon=False, fontsize=10.5)
    fig.subplots_adjust(top=0.7, bottom=0.21)
    save(fig, docs, "information")


def plot_pace(r, docs):
    rows = [(k, r["arms"][k]) for k in GROUPS["Pace"] if "change" in r["arms"].get(k, {})]
    if not rows:
        return print("skipped the pace chart: no finished pace arms")
    fig, (ax,) = canvas(
        "Does a bigger finish-time bonus buy speed?",
        "Change from the control, which has a bonus of 6. Whiskers show 95% paired intervals.",
        f"Speed is on normal tasks both pilots finished. Score is the mean finish rate over four panels. {seeds_note([v for _, v in rows])}.",
        6.8, 1, left=0.09, right=0.96,
    )  # fmt: skip
    points = [("Bonus 6 (control)", [0, 0, 0], [0, 0, 0])]
    points += [(k.replace("pace", "Bonus "), v["change"]["panels"]["normal"]["speed"], v["change"]["score"]) for k, v in rows]
    ax.grid(color=GRID)
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvline(0, color=GRAY, lw=1)
    ax.plot([x[0] for _, x, _ in points], [y[0] for _, _, y in points], color=TEAL, lw=1.2, alpha=0.5)
    for name, x, y in points:
        ax.plot(x[1:], [y[0], y[0]], color=TEAL, lw=2)
        ax.plot([x[0], x[0]], y[1:], color=TEAL, lw=2)
        ax.scatter(x[0], y[0], s=76, color=TEAL, edgecolor="white", zorder=5)
        ax.annotate(name, (x[0], y[0]), (9, 9), textcoords="offset points", weight="bold")
    xs, ys = [v for _, x, _ in points for v in x], [v for _, _, y in points for v in y]
    ax.set_xlim(min(xs) - 0.3, max(*xs, 1) + 0.8)
    ax.set_ylim(min(*ys, -0.5) - 0.4, max(ys) + 0.6)
    right, top = ax.get_xlim()[1], ax.get_ylim()[1]
    ax.fill_between([1, right], -0.5, top, color=TEAL, alpha=0.07, lw=0)
    ax.text(right, top + 0.01 * (top - ax.get_ylim()[0]), "Shaded: passes, at least 1 km/h faster and at most 0.5 points of score lost", ha="right", va="bottom", color=GRAY, fontsize=10)
    ax.set_xlabel("Change in speed, km/h", color=GRAY, labelpad=11)
    ax.set_ylabel("Change in score, percentage points", color=GRAY)
    fig.subplots_adjust(top=0.79)
    save(fig, docs, "pace")


def plot_centring(r, docs):
    sides = []
    for panel, title, color in (("normal", "Normal", TEAL), ("rough-normal", "2.5 times turbulence", ORANGE)):
        got = {x["setting"]: x for x in r["centring"] if x["panel"] == panel}
        names = [*SETTING_LABELS, *(k for k in got if k not in SETTING_LABELS and k != "today")]
        rows = [(setting_label(k), got[k]["change"]["finish"]) for k in names if k in got]
        sides += [(rows, color, title)] if rows else []
    if not sides:
        return print("skipped the centring chart: no finished settings")
    fig, axes = canvas(
        "Can the autopilot circle closer to the core?",
        "Change in finishes against today's filter, with the same unchanged pilot. Whiskers show 95% paired intervals.",
        "The true centre is a guide that no real cockpit could have. One pilot (seed 4), not retrained. * Chosen for retraining.",
        3.2 + 0.36 * max(len(s[0]) for s in sides), len(sides), left=0.19, right=0.914, wspace=0.86,
    )  # fmt: skip
    for ax, (rows, color, title) in zip(axes, sides, strict=True):
        whiskers(ax, rows, color, title, "Percentage points")
    save(fig, docs, "centring")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("table", "write", "plot"))
    p.add_argument("--first", type=int, default=956, help="first flight seed in millions; other values write results-<first>.json")
    p.add_argument("--results", type=Path, help="folder holding flights-956 and tune, for tests")
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    if a.stage == "write" and a.results and a.docs == DOCS:
        p.error("--results needs --docs, so that test numbers never reach the published folder")
    out = a.docs / f"results{suffix(a.first)}.json"
    if a.stage == "plot":
        if a.first != 956:
            p.error("the charts describe the 956 flights")
        r = json.loads(out.read_text())
        for draw in (plot_scores, plot_information, plot_pace, plot_centring):
            draw(r, a.docs)
    else:
        r, rows = results(a.results or DOCS.parents[2] / "experiments/results/world/sensing", a.first)
        show(r)
        if a.stage == "write":
            a.docs.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")
            pd.DataFrame(rows).to_csv(a.docs / f"scores{suffix(a.first)}.csv", index=False, float_format="%.5f")
            print("\nsaved", out)
