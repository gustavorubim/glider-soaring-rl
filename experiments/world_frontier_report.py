"""Read only complete flight panels. Pair weather and training seeds before deciding."""

import argparse
import json
from pathlib import Path

import pandas as pd
from world_frontier_flights import FACTORS, LOCK, STANDARD, configuration, expected, identity, read
from world_frontier_map import OUT
from world_frontier_train import ARMS
from world_frontier_weather import DOCS
from world_transfer import SEEDS, digest
from world_transfer_report import compare, eligible, matched, metrics

from soaring_rl.world import flight as f


def derive(d):
    done = d.outcome == f.FINISHED
    at_floor = d.outcome.isin([f.FIELD, f.CRASHED])
    if ((d.approach + d.closest_approach + d.closest_proxy > 0) & ~at_floor).any():
        raise ValueError("Field proxy outside a floor outcome")
    if (d.closest_proxy < (d.outcome == f.FIELD).astype(int)).any():
        raise ValueError("Selected field closer than nearest field")
    return d.assign(
        finish=done,
        reserve=done & (d.low >= 300),
        field=d.outcome == f.FIELD,
        no_field=d.outcome == f.CRASHED,
        timeout=d.outcome == f.TIMEOUT,
        override=d.overrides > 0,
        speed=3600 * d.km / d.seconds,
        circle=d.circle_s / 60,
        floor=at_floor,
    )


def summarize(d):
    def pct(a, b):
        return 100 * float(a) / b if b else None

    return dict(
        **metrics(d),
        low_seconds=d.low_s.mean(),
        weak_decisions=d.weak.sum(),
        weak_stay_pct=pct(d.weak_stay.sum(), d.weak.sum()),
        useful_decisions=d.useful.sum(),
        useful_leave_pct=pct(d.useful_leave.sum(), d.useful.sum()),
        at_floor=d.floor.sum(),
        approach=d.approach.sum(),
        nearest=d.closest_approach.sum(),
        nearest_distance=d.closest_proxy.sum(),
        missed_but_reached=(d.no_field & (d.approach == 1)).sum(),
        passed_but_failed=(d.field & (d.approach == 0)).sum(),
    )


def choose(comparisons):
    def rank(a):
        stats = comparisons[a]
        return (
            eligible(stats),
            sum(stats[p][m][0] for p in STANDARD for m in ("finish", "reserve")),
            stats["normal"]["speed"][0],
        )

    return max(ARMS, key=rank)


def promote(valid, stats, wins):
    return bool(valid and eligible(stats) and wins >= 4 and stats["stress"]["finish"][1] > 0)


def report(split):
    cfg = configuration(split)
    winner = None
    if split == "frontier":
        lock = json.loads(LOCK.read_text())
        if digest(Path(__file__)) != lock["report"] or digest(DOCS / "val.json") != lock["val"]:
            raise ValueError("Validation or analysis changed since freeze")
        winner = lock["winner"]
    table, rows, conditions, comparisons, paired, receipts = {}, {}, [], {}, [], {}
    for p, arm, s in expected(split, winner):
        path = OUT / split / p / f"{arm}-{s}.csv"
        info = identity(cfg, split, p, arm, s)
        d = derive(read(path, info))
        table[p, arm, s] = d
        key = f"{p}/{arm}-{s}"
        receipts[key] = dict(weights=info["weights"], map_sha=info["map_sha"], csv=digest(path))
        rows[key] = dict(panel=p, arm=arm, seed=s, **summarize(d))
        for c, sub in d.groupby("condition"):
            conditions.append(dict(panel=p, arm=arm, seed=s, condition=c, **summarize(sub)))

    def versus(label, p, arm, ref_panel, ref_arm):
        pairs = [(table[p, arm, s], table[ref_panel, ref_arm, s]) for s in SEEDS]
        result = compare(pairs)
        comparisons.setdefault(label, {})[p] = result
        for (a, b), s in zip(pairs, SEEDS, strict=True):
            diff = matched(a, b)
            paired.append(
                dict(
                    panel=p,
                    comparison=label,
                    seed=s,
                    pilot=arm,
                    reference=ref_arm,
                    reference_panel=ref_panel,
                    shared=int(diff.speed.count()),
                    gained=int((a.finish & ~b.finish).sum()),
                    lost=int((~a.finish & b.finish).sum()),
                    **diff.mean().to_dict(),
                )
            )
        print(
            label,
            p,
            *(f"{k} {result[k][0]:+.2f}" for k in ("finish", "reserve", "no_field", "speed")),
            flush=True,
        )

    for p in STANDARD:
        for arm in ARMS if split == "val" else dict.fromkeys(("extra", winner)):
            versus(arm, p, arm, p, "wide")
            if arm != "extra":
                versus(arm + "-vs-extra", p, arm, p, "extra")
        if split == "val":
            for a, b in (("both", "thermal"), ("both", "prob"), ("prob", "blind")):
                versus(a + "-vs-" + b, p, a, p, b)
    if split == "val":
        for p in FACTORS:
            versus("single-factor", p, "wide", "normal", "wide")
        versus("guard-off", "unguarded", "wide", "stress", "wide")
        versus("poor-reference", "poor-reference", "wide", "drift", "wide")
    versus("drift", "drift", "wide", "stress", "wide")
    versus("ground", "reference", "wide", "drift", "wide")
    versus("combined-stress", "stress", "wide", "normal", "wide")

    result = dict(weather=cfg["weather"], receipts=receipts, differences=comparisons)
    if split == "val":
        winner = choose(comparisons)
        result.update(winner=winner, eligible=eligible(comparisons[winner]))
    else:
        wins = sum(
            r["finish"] > 0 for r in paired if r["panel"] == "stress" and r["comparison"] == winner
        )
        result.update(
            winner=winner,
            eligible=eligible(comparisons[winner]),
            stress_wins=wins,
            promote=promote(lock["eligible"], comparisons[winner], wins),
        )
    for suffix, records in (
        ("scores", list(rows.values())),
        ("conditions", conditions),
        ("paired", paired),
    ):
        pd.DataFrame(records).to_csv(
            DOCS / f"{split}-{suffix}.csv", index=False, float_format="%.6f"
        )
    print("choice", winner, "eligible", result["eligible"], "promote", result.get("promote"))
    (DOCS / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("val", "frontier"))
    report(p.parse_args().split)
