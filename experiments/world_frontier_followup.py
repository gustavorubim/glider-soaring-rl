"""Where does the stress gain come from? Review flights on the 2021 days, after the confirmation was opened.

The stress setting multiplies turbulence by 2.5 along with its other changes. These panels separate the two, add
large-eddy skies, and fly a pilot shown the true lift and the conventional pilot for scale. They are exploratory.

Usage: world_frontier_followup.py fly       fly the missing panels with the locked checkpoints and weather
       world_frontier_followup.py report    write docs/world/frontier/followup.json
"""

import argparse
import json

import pandas as pd
import torch
from world_frontier_flights import COUNT, FIRST, configuration
from world_frontier_map import OUT
from world_frontier_train import target
from world_frontier_weather import ARCHIVE, DOCS
from world_tools import Classic, Network, fly, summary
from world_transfer import FROZEN, ROOT, SEEDS, digest
from world_transfer_report import compare

from soaring_rl.world import fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load

RUNS = OUT / "followup"
START = FIRST["frontier"]
ARMS = ("wide", "extra", "blind")
REFERENCES = ("upper", "classic")
PANELS = {
    "normal": dict(shift=0.0),
    "stress": dict(shift=1.0),
    # 0.4 cancels the 2.5 in the stress setting, leaving ordinary turbulence.
    "calm-stress": dict(shift=1.0, tune=dict(rough=0.4)),
    "rough-normal": dict(shift=0.0, tune=dict(rough=2.5)),
    "les": dict(shift=0.0, les=1.0),
}
CONFIRMED = ("normal", "stress")  # The confirmation already flew the three trained arms here.


def source(panel, arm, seed):
    if panel in CONFIRMED and arm in ARMS:
        return OUT / "frontier" / panel / f"{arm}-{seed}.csv"
    return RUNS / f"{panel}--{arm}-{seed}.csv"


def expected():
    for panel in PANELS:
        if panel not in CONFIRMED:
            yield from ((panel, arm, s) for s in SEEDS for arm in ARMS)
        if panel != "les":
            yield from ((panel, arm, 1) for arm in REFERENCES)


def entrant(arm, seed, learned):
    if arm == "classic":
        tuned = json.loads((ROOT / "docs/world/classic.json").read_text())
        return Classic(tuned["without_map"]["params"], False), None
    if arm == "upper":
        row = json.loads(FROZEN.read_text())["upper"]
        if digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Changed reference pilot")
        return Network(load(ROOT / row["path"])[0]), lift.Perfect()
    return Network(load(target(arm, seed))[0]), None if arm == "blind" else learned


@torch.no_grad()
def flights():
    from world_les import library

    torch.set_num_threads(1)
    configuration("frontier")
    RUNS.mkdir(parents=True, exist_ok=True)
    fleet.Book._cache = fleet.Book(ARCHIVE)
    fleet._STARTS.clear()
    learned, volumes = lift.load(), library("val")
    for panel, arm, s in expected():
        path = source(panel, arm, s)
        if path.exists():
            continue
        pilot, est = entrant(arm, s, learned)
        kw = dict(PANELS[panel], **(dict(volumes=volumes) if panel == "les" else {}))
        d = fly(pilot, range(START, START + COUNT), n=1536, split="frontier", estimator=est, every=24,
                seconds=10, **kw)  # fmt: skip
        d.to_csv(path, index=False)
        print(panel, arm, s, summary(d).round(2).to_dict(), flush=True)


def read(panel, arm, seed):
    d = pd.read_csv(source(panel, arm, seed))
    if d.seed.tolist() != list(range(START, START + COUNT)):
        raise ValueError(f"Incomplete panel {panel} {arm}-{seed}")
    ok = d.outcome == f.FINISHED
    return d.assign(
        finish=ok, reserve=ok & (d.low >= f.RESERVE), field=d.outcome == f.FIELD, no_field=d.outcome == f.CRASHED,
        timeout=d.outcome == f.TIMEOUT, override=d.overrides > 0, speed=3600 * d.km / d.seconds, circle=d.circle_s / 60,
    )  # fmt: skip


def report():
    lock, out = configuration("frontier"), {}
    for panel in PANELS:
        d = {arm: [read(panel, arm, s) for s in SEEDS] for arm in ARMS}
        sides = [("extra", "wide"), ("blind", "wide"), ("blind", "extra")]
        if panel != "les":
            # One reference pilot each, paired with all five seeds of the trained arms.
            d |= {arm: [read(panel, arm, 1)] * len(SEEDS) for arm in REFERENCES}
            sides += [(arm, "classic") for arm in ARMS] + [("upper", arm) for arm in ARMS]
        means = {a: {k: 100 * sum(x[k].mean() for x in v) / len(v) for k in ("finish", "reserve", "no_field")} for a, v in d.items()}
        diffs = {}
        for a, b in sides:
            pairs = list(zip(d[a], d[b], strict=True))
            by_seed = {str(s): 100 * (x.finish.mean() - y.finish.mean()) for s, (x, y) in zip(SEEDS, pairs, strict=True)}
            diffs[f"{a}-vs-{b}"] = dict(compare(pairs), finish_by_seed=by_seed)
            print(panel, a, "vs", b, {k: [round(v, 2) for v in diffs[f"{a}-vs-{b}"][k]] for k in ("finish", "reserve", "speed")})
        names = [(a, s) for a in ARMS for s in SEEDS] + [(a, 1) for a in REFERENCES if a in d]
        out[panel] = dict(settings=PANELS[panel], means=means, differences=diffs,
                          csv={f"{a}-{s}": digest(source(panel, a, s)) for a, s in names})  # fmt: skip
    result = dict(flown_after_confirmation=True, first=START, count=COUNT, weather=lock["weather"], panels=out)
    (DOCS / "followup.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fly", "report"))
    {"fly": flights, "report": report}[p.parse_args().stage]()
