"""Sensitivity check for replaying a scored task at a different batch size."""

import json

import numpy as np
import pandas as pd
import torch
from world_frontier_flights import COUNT, LOCK, STATS, Logged, configuration, identity, read
from world_frontier_map import OUT
from world_frontier_media import setup
from world_frontier_report import derive
from world_frontier_weather import DOCS
from world_tools import fly
from world_transfer_report import compare, metrics


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    winner = json.loads(LOCK.read_text())["winner"]
    cfg = configuration("val")
    flights = {}
    summary = {}
    for arm in ("wide", winner):
        ref = read(OUT / "val" / "stress" / f"{arm}-4.csv", identity(cfg, "val", "stress", arm, 4))
        model, kw = setup(arm)
        pilot = Logged(model)
        alt = fly(pilot, ref.seed, n=768, watch=pilot.watch, **kw)
        if len(alt) != COUNT or not np.array_equal(alt.seed, ref.seed):
            raise ValueError("Mismatched scenarios")
        alt = alt.merge(
            pd.DataFrame(pilot.events, columns=["seed", *STATS]), on="seed", validate="one_to_one"
        )
        a, b = derive(ref), derive(alt)
        flights[arm] = (a, b)
        summary[arm] = dict(
            original=metrics(a),
            alternate=metrics(b),
            time_and_result=int(
                (
                    (a.outcome == b.outcome) & np.isclose(a.seconds, b.seconds, rtol=0, atol=0.01)
                ).sum()
            ),
            finish_flips=int((a.finish != b.finish).sum()),
        )
        print(arm, summary[arm], flush=True)
    for i, key in enumerate(("1536", "768")):
        summary[key] = compare([(flights[winner][i], flights["wide"][i])])
    (DOCS / "batch.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
