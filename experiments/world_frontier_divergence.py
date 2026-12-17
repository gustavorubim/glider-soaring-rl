"""Replay the old stress panel and locate the first different flight-mode command."""

import json

import numpy as np
import pandas as pd
import torch
from world_frontier_train import IDX, parent
from world_frontier_weather import DOCS
from world_holdout import ARCHIVE
from world_robustness import COUNT, FIRST, STUDY
from world_tools import Network, fly
from world_transfer import ROOT, digest

from soaring_rl.world import fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load

START = FIRST["confirm"]
N = 2162


class Trace(Network):
    def __init__(self, path, start=START):
        super().__init__(load(path)[0])
        self.start = start
        self.command = np.full((COUNT, N), -1, np.int8)
        self.height = np.zeros((COUNT, N), np.float32)
        self.rate = np.zeros_like(self.height)

    def __call__(self, obs, flt):
        action, plan = super().__call__(obs, flt)
        ix = np.array([name["seed"] - self.start if name else -1 for name in flt.names])
        j = np.flatnonzero(ix >= 0)
        k = np.rint((flt.st[j, f.S_T] - flt.pr[j, f.P_T0]) / 10).astype(int)
        key = (ix[j], k)
        self.command[key] = action[j]
        self.height[key] = 1000 * obs[j, IDX["agl"]]
        self.rate[key] = 3 * obs[j, IDX["te30"]]
        return action, plan


def label(old, new):
    turning = (f.LEFT, f.RIGHT)
    if old == f.LAND or new == f.LAND:
        return "field"
    if old in turning and new in turning:
        return "reversal"
    return "candidate enters or stays" if new in turning else "candidate cruises"


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    previous = json.loads((DOCS.parent / "robustness/confirm.json").read_text())
    if digest(ARCHIVE) != previous["weather"]:
        raise ValueError("Archive mismatch")
    fleet.Book._cache = fleet.Book(ARCHIVE)
    fleet._STARTS.clear()
    est = lift.load()
    traces = []
    for name, path in (("base-4", ROOT / "models/world/pilot.pt"), ("wide-4", parent(4))):
        saved = STUDY / "confirm" / "stress" / (name + ".csv")
        receipt = previous["receipts"]["stress/" + name]
        if digest(saved) != receipt["csv"] or digest(path) != receipt["weights"]:
            raise ValueError(name)
        a = Trace(path)
        d = fly(
            a,
            range(START, START + COUNT),
            n=1536,
            split="confirm",
            shift=1.0,
            estimator=est,
            every=24,
            seconds=10,
        )
        old = pd.read_csv(saved)
        a.ok = old.outcome.to_numpy() == f.FINISHED
        a.match = (d.outcome == old.outcome).to_numpy() & np.isclose(
            d.seconds, old.seconds, atol=0.01, rtol=0
        )
        traces.append(a)
        print(name, "replayed exactly in outcome and time", a.match.sum(), flush=True)
    summarize(*traces, filename="first-mode.csv")


def summarize(original, wide, filename):
    rows = []
    for i in np.flatnonzero(original.ok != wide.ok):
        old, new = original.command[i], wide.command[i]
        change = np.flatnonzero((old != new) & (old >= 0) & (new >= 0))
        kind = "no different mode"
        seconds = agl = te = None
        if not (original.match[i] and wide.match[i]):
            kind = "replay drift"
        elif len(change):
            j = change[0]
            kind = label(old[j], new[j])
            seconds = j * 10
            agl = wide.height[i, j]
            te = wide.rate[i, j]
        rows.append(
            dict(
                seed=original.start + i,
                result="gain" if wide.ok[i] else "loss",
                first=kind,
                elapsed_s=seconds,
                candidate_agl=agl,
                candidate_te30=te,
            )
        )
    d = pd.DataFrame(rows)
    if filename == "first-mode.csv":
        d["first"] = d["first"].str.replace("candidate", "wider")
        d.rename(columns={"candidate_agl": "wide_agl", "candidate_te30": "wide_te30"}, inplace=True)
    d.to_csv(DOCS / filename, index=False, float_format="%.2f")
    print(pd.crosstab(d["first"], d.result))


if __name__ == "__main__":
    main()
