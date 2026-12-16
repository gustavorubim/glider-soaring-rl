"""Follow-up to the World robustness study, flown after its confirmation panel was opened.

The confirmation compared the wider pilots with their parents only. This adds the equal-budget PPO control on the
same 2022 tasks, then three panels the study did not have. It cannot change the promotion, which was already made.

Usage: world_transfer_control.py fly       fly the missing panels with the locked checkpoints, lift map and weather
       world_transfer_control.py report    write docs/world/robustness/control.json
"""

import argparse
import json

import pandas as pd
import torch
from world_holdout import ARCHIVE
from world_robustness import COUNT, DOCS, FIRST, LOCK, STUDY, manifest
from world_tools import Network, fly, summary
from world_transfer import SEEDS, checkpoint, digest
from world_transfer_report import compare

from soaring_rl.world import fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load

OUT = STUDY / "control"
ALL = ("base", "control", "wide")
OFFICIAL, FRESH = FIRST["confirm"], 961_000_000
# Panel: the pilots to fly, the first seed and the simulator settings.
PANELS = {
    "official-normal": (("control",), OFFICIAL, dict(shift=0.0)),
    "official-stress": (("control",), OFFICIAL, dict(shift=1.0)),
    "les": (ALL, OFFICIAL, dict(shift=0.0, les=1.0)),
    "shift15": (ALL, OFFICIAL, dict(shift=1.5)),
    "fresh-stress": (ALL, FRESH, dict(shift=1.0)),
}


def locked():
    lock = json.loads(LOCK.read_text())
    if any(lock[k] != v for k, v in manifest().items()) or digest(ARCHIVE) != lock["weather"]:
        raise ValueError("Locked sources, settings or weather changed")
    return lock


def flights():
    lock = locked()
    for s in SEEDS:
        for arm in ("base", "wide"):
            if digest(checkpoint(arm, s)) != lock["finalists"][f"{arm}-{s}"]:
                raise ValueError(f"Changed checkpoint {arm}-{s}")
    from world_les import library

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    fleet.Book._cache = fleet.Book(ARCHIVE)
    fleet._STARTS.clear()
    est, volumes = lift.load(), library("val")
    for panel, (arms, first, kw) in PANELS.items():
        if kw.get("les"):
            kw = dict(kw, volumes=volumes)
        for s in SEEDS:
            for arm in arms:
                path = OUT / f"{panel}--{arm}-{s}.csv"
                if path.exists():
                    continue
                d = fly(Network(load(checkpoint(arm, s))[0]), range(first, first + COUNT), n=1536, split="confirm",
                        estimator=est, every=24, seconds=10, **kw)  # fmt: skip
                d.to_csv(path, index=False)
                print(panel, arm, s, summary(d).round(2).to_dict(), flush=True)


def source(panel, arm, seed):
    """The confirmation already flew the original and wider pilots on the official panels."""
    if arm not in PANELS[panel][0]:
        return STUDY / "confirm" / panel.removeprefix("official-") / f"{arm}-{seed}.csv"
    return OUT / f"{panel}--{arm}-{seed}.csv"


def read(panel, arm, seed):
    d = pd.read_csv(source(panel, arm, seed))
    first = PANELS[panel][1]
    if d.seed.tolist() != list(range(first, first + COUNT)):
        raise ValueError(f"Incomplete panel {panel} {arm}-{seed}")
    ok = d.outcome == f.FINISHED
    return d.assign(
        finish=ok, reserve=ok & (d.low >= f.RESERVE), field=d.outcome == f.FIELD, no_field=d.outcome == f.CRASHED,
        timeout=d.outcome == f.TIMEOUT, override=d.overrides > 0, speed=3600 * d.km / d.seconds, circle=d.circle_s / 60,
    )  # fmt: skip


def report():
    lock, out = locked(), {}
    for panel in PANELS:
        d = {arm: [read(panel, arm, s) for s in SEEDS] for arm in ALL}
        means = {a: {k: 100 * sum(x[k].mean() for x in v) / len(SEEDS) for k in ("finish", "reserve", "no_field")} for a, v in d.items()}
        diffs = {}
        for a, b in (("wide", "base"), ("wide", "control"), ("control", "base")):
            pairs = list(zip(d[a], d[b], strict=True))
            by_seed = {str(s): 100 * (x.finish.mean() - y.finish.mean()) for s, (x, y) in zip(SEEDS, pairs, strict=True)}
            diffs[f"{a}-vs-{b}"] = dict(compare(pairs), finish_by_seed=by_seed)
            print(panel, a, "vs", b, {k: [round(v, 2) for v in diffs[f"{a}-vs-{b}"][k]] for k in ("finish", "reserve", "no_field")})
        files = {f"{a}-{s}": digest(source(panel, a, s)) for a in ALL for s in SEEDS}
        out[panel] = dict(first=PANELS[panel][1], settings=PANELS[panel][2], means=means, differences=diffs, csv=files)
    weights = {f"control-{s}": digest(checkpoint("control", s)) for s in SEEDS}
    result = dict(flown_after_confirmation=True, count=COUNT, weather=lock["weather"], control_weights=weights, panels=out)
    (DOCS / "control.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fly", "report"))
    {"fly": flights, "report": report}[p.parse_args().stage]()
