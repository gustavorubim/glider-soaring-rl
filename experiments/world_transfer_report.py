"""Audit saved flights, select on validation, and summarize the locked comparison."""

import argparse
import json

import numpy as np
import pandas as pd
from world_robustness import DOCS, LOCK, PANELS, SENSOR, arm_file, manifest, read_rows
from world_tools import paired
from world_transfer import ARMS, ROOT, SEEDS, STUDY, digest

from soaring_rl.world import flight as f

SCENARIO = ["seed", "day", "hour", "region", "glider", "km", "limit", "condition", "les", "elev"]
METRICS = ["finish", "reserve", "field", "no_field", "timeout", "override"]


def read(folder, name, split, config):
    path = folder / (name + ".csv")
    meta = json.loads(path.with_suffix(".json").read_text())
    arm, seed, *suffix = name.split("-", 2)
    weights = None if arm == "classic" else digest(arm_file(arm, int(seed)))
    expected = dict(
        config,
        arm=arm,
        seed=int(seed),
        weights=weights,
        split=split,
        panel=folder.name,
        csv=digest(path),
        settings=SENSOR[suffix[0]] if suffix else {},
    )
    if meta != expected:
        raise ValueError(f"Incorrect manifest for {path}")
    d = read_rows(path, split)
    ok = d.outcome == f.FINISHED
    return d.assign(
        finish=ok,
        reserve=ok & (d.low >= f.RESERVE),
        field=d.outcome == f.FIELD,
        no_field=d.outcome == f.CRASHED,
        timeout=d.outcome == f.TIMEOUT,
        override=d.overrides > 0,
        speed=3600 * d.km / d.seconds,
        circle=d.circle_s / 60,
    )


def metrics(d):
    row = (d[METRICS].mean() * 100).to_dict()
    row.update(
        n=len(d),
        days=len(d[["region", "day"]].drop_duplicates()),
        field_count=int(d.field.sum()),
        no_field_count=int(d.no_field.sum()),
        finished_count=int(d.finish.sum()),
        reserve_count=int(d.reserve.sum()),
    )
    return row


def matched(a, b):
    if not a[SCENARIO].equals(b[SCENARIO]):
        raise ValueError("Scenario mismatch")
    both = a.finish & b.finish
    delta = 100 * (a[METRICS].astype(float) - b[METRICS].astype(float))
    for k in ("speed", "circle", "low"):
        delta[k] = (a[k] - b[k]).where(both)
    return delta


def compare(pairs, draws=4000):
    """Equal weight per training seed. Resample the same days for each seed."""
    a0 = pairs[0][0]
    groups, ids = np.unique(a0.day.astype(str) + a0.region, return_inverse=True)
    rng = np.random.default_rng(73091)
    nd, ns = len(groups), len(pairs)
    # Matrix of day multiplicities, preserving all starts for each sampled day.
    days = rng.multinomial(nd, np.full(nd, 1 / nd), size=draws)
    seeds = rng.multinomial(ns, np.full(ns, 1 / ns), size=draws)
    by_seed, sims = [], []
    for a, b in pairs:
        if not a[SCENARIO].equals(a0[SCENARIO]):
            raise ValueError("Training seeds did not fly identical tasks")
        delta = matched(a, b)
        for k in ("finish", "reserve"):
            np.testing.assert_allclose(paired(a, b, k)[0], delta[k].mean(), atol=1e-10)
        by_seed.append(delta.mean())
        sums = delta.groupby(ids).sum().to_numpy()
        counts = delta.groupby(ids).count().to_numpy()
        with np.errstate(invalid="ignore"):
            sims.append((days @ sums) / (days @ counts))
    avg = pd.DataFrame(by_seed).mean()
    samples = np.einsum("bi,ibm->bm", seeds, np.stack(sims)) / ns
    if not np.isfinite(samples).all():
        raise ValueError("Too few shared finishes for stratified speed intervals")
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        k: [float(v), float(lo), float(hi)]
        for (k, v), lo, hi in zip(avg.items(), low, high, strict=True)
    }


def eligible(d):
    normal = d["normal"]
    return (
        min(normal[k][0] for k in ("finish", "reserve", "speed")) >= -1.0
        and max(d[p]["no_field"][0] for p in PANELS) <= 0.5
    )


def select(comparisons):
    def rank(arm):
        a = comparisons[arm]
        return (
            eligible(a),
            sum(a[p][k][0] for p in PANELS for k in ("finish", "reserve")),
            a["normal"]["speed"][0],
        )

    winner = max(ARMS, key=rank)
    allowed = [k for k in ("ground", "margin") if eligible(comparisons[k])]
    sensor = min(allowed, key=lambda k: comparisons[k]["stress"]["no_field"][0], default=None)
    return winner, sensor


def report(split):
    config = manifest()
    if split == "confirm":
        lock = json.loads(LOCK.read_text())
        if any(lock[k] != v for k, v in config.items()):
            raise ValueError("Code or settings differ from the confirmation lock")
        for key, weight in lock["finalists"].items():
            arm, seed = key.split("-")
            if digest(arm_file(arm, int(seed))) != weight:
                raise ValueError(f"Changed checkpoint {key}")
        config["weather"] = lock["weather"]
        arms = [lock["winner"]]
        sensors = [lock["sensor"]] if lock["sensor"] else []
    else:
        config["weather"] = digest(ROOT / "data/world/hrrr.npz")
        arms, sensors = ARMS, list(SENSOR)
    data, conditions, comparisons, rows = [], [], {}, []
    receipts, overlap = {}, {}
    for panel in PANELS:
        folder = STUDY / split / panel
        scenarios = {}

        def get(name):
            if name not in scenarios:
                d = read(folder, name, split, config)
                scenarios[name] = d
                meta = json.loads((folder / (name + ".json")).read_text())
                receipts[panel + "/" + name] = {k: meta[k] for k in ("csv", "weights", "settings")}
                data.append(dict(panel=panel, name=name, **metrics(d)))
                for c, group in d.groupby("condition"):
                    conditions.append(dict(panel=panel, name=name, condition=c, **metrics(group)))
            return scenarios[name]

        def compare_group(label, names, bases):
            pairs = [(get(a), get(b)) for a, b in zip(names, bases, strict=True)]
            stats = compare(pairs)
            comparisons.setdefault(label, {})[panel] = stats
            for a, b, (x, y) in zip(names, bases, pairs, strict=True):
                delta = matched(x, y)
                rows.append(
                    dict(
                        panel=panel,
                        comparison=label,
                        pilot=a,
                        reference=b,
                        shared=int(delta.speed.count()),
                        gained=int((x.finish & ~y.finish).sum()),
                        lost=int((~x.finish & y.finish).sum()),
                        **delta.mean().to_dict(),
                    )
                )
            print(
                panel,
                label,
                *(
                    f"{k} {stats[k][0]:+.2f}"
                    for k in ("finish", "reserve", "speed", "circle", "no_field")
                ),
            )

        for arm in arms:
            compare_group(arm, [f"{arm}-{s}" for s in SEEDS], [f"base-{s}" for s in SEEDS])
        for s in sensors:
            compare_group(s, [f"base-4-{s}"], ["base-4"])
        if split == "confirm":
            chosen = arms[0] + "-4"
            compare_group("vs-classic", [chosen], ["classic-4"])
            compare_group("vs-upper", [chosen], ["upper-1"])
            compare_group("base-vs-classic", ["base-4"], ["classic-4"])
            compare_group("base-vs-upper", ["base-4"], ["upper-1"])
            finished = pd.DataFrame(
                {
                    k: d.finish
                    for k, d in scenarios.items()
                    if k.split("-")[0] in ("classic", "upper", "base", arms[0])
                    and k.count("-") == 1
                }
            )
            failed = ~finished["base-4"]
            overlap[panel] = dict(
                pilots=list(finished),
                parent_failed=int(failed.sum()),
                all_failed=int((~finished.any(axis=1)).sum()),
                upper_rescues=int((failed & finished["upper-1"]).sum()),
            )
            if sensors:
                compare_group("combined", [chosen + "-" + sensors[0]], ["base-4"])
                compare_group("sensor-on-finalist", [chosen + "-" + sensors[0]], [chosen])
        else:
            for arm in ("wide", "guided", "both"):
                compare_group(
                    arm + "-vs-control",
                    [f"{arm}-{s}" for s in SEEDS],
                    [f"control-{s}" for s in SEEDS],
                )
            compare_group("margin-at-high40", ["base-4-high40-margin"], ["base-4-high40"])
            compare_group("bias-effect", ["base-4-high40"], ["base-4-zero"])

    DOCS.mkdir(parents=True, exist_ok=True)
    for suffix, records in (("scores", data), ("conditions", conditions), ("paired", rows)):
        pd.DataFrame(records).to_csv(
            DOCS / f"{split}-{suffix}.csv", index=False, float_format="%.5f"
        )
    result = {"differences": comparisons, "weather": config["weather"], "receipts": receipts}
    if split == "val":
        winner, sensor = select(comparisons)
        print("selected", winner, sensor)
        result.update(winner=winner, eligible=eligible(comparisons[winner]), sensor=sensor)
    else:
        choice = json.loads((DOCS / "val.json").read_text())
        if (choice["winner"], choice["sensor"]) != (lock["winner"], lock["sensor"]):
            raise ValueError("Confirmation differs from validation choice")
        c = comparisons[arms[0]]
        wins = sum(
            r["finish"] > 0 for r in rows if r["panel"] == "stress" and r["comparison"] == arms[0]
        )
        result.update(
            overlap=overlap,
            stress_wins=wins,
            promote=choice["eligible"]
            and eligible(c)
            and wins >= 4
            and c["stress"]["finish"][1] > 0,
        )
        print("stress wins", wins, "promote", result["promote"])
    (DOCS / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("val", "confirm"))
    report(p.parse_args().split)
