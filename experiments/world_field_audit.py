"""Replay validation flights to distinguish the selected field from the nearest field.

This is a diagnostic. It never changes the official outcome or the pilot's observations.
"""

import math

import numpy as np
import pandas as pd
import torch
from numba import njit
from world_robustness import DOCS, PANELS, SENSOR, manifest
from world_tools import Network, fly
from world_transfer import ROOT, STUDY, digest
from world_transfer_report import read

from soaring_rl.world import air, fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.policy import load


@njit
def nearest(s, p):
    """Same synthetic fields and instrument position as flight.fields, ranked by range."""
    x, y, size = s[f.S_GX], s[f.S_GY], 2500.0
    ci, cj = math.floor(x / size), math.floor(y / size)
    closest = 30000.0
    for i in range(ci - 3, ci + 4):
        for j in range(cj - 3, cj + 4):
            h = air.key(p[f.P_FIELD_SEED], i, j, 5)
            if air.unit(h, 0) <= p[f.P_FIELD_PROB]:
                dx = (i + air.unit(h, 1)) * size - x
                dy = (j + air.unit(h, 2)) * size - y
                closest = min(closest, math.hypot(dx, dy))
    return closest


@torch.no_grad()
def replay(panel, sensor, actor, est, config):
    name = "base-4" + ("-" + sensor if sensor else "")
    d = read(STUDY / "val" / panel, name, "val", config)
    ends = []

    def watch(batch):
        for i in np.flatnonzero(batch.ended):
            s, p = batch.st[i], batch.pr[i]
            if s[f.S_OUTCOME] not in (f.FIELD, f.CRASHED):
                continue
            best = np.zeros((3, 4))
            f.fields(s, p, best)
            threshold = 10.0 * (s[f.S_H] - s[f.S_GND] - 50.0)
            closest = nearest(s, p)
            if closest > best[0, 2] + 1e-6 or (best[0, 2] < threshold) != (
                s[f.S_OUTCOME] == f.FIELD
            ):
                raise ValueError("Field reconstruction disagrees with simulator")
            ends.append((best[0, 2] >= threshold, closest >= threshold, best[0, 2] - closest))

    rows = fly(
        Network(actor),
        d.seed,
        n=1536,
        split="val",
        shift=PANELS[panel],
        watch=watch,
        estimator=est,
        every=config["every"],
        seconds=config["seconds"],
        **SENSOR.get(sensor, {}),
    )
    for key in ("seed", "outcome", "seconds", "overrides"):
        np.testing.assert_array_equal(rows[key], d[key])
    missed, outside, extra = np.array(ends).T
    return dict(
        panel=panel,
        pilot=name,
        flights=len(d),
        at_floor=len(ends),
        selected_outside=int(missed.sum()),
        nearest_outside=int(outside.sum()),
        closer_pass=int((missed - outside).sum()),
        ranked_farther=int((extra > 1e-6).sum()),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    actor, _ = load(ROOT / "models/world/pilot.pt")
    est = lift.load()
    config = dict(manifest(), weather=digest(fleet.WEATHER))
    report = []
    for panel, sensor in [
        ("normal", None),
        ("stress", None),
        ("stress", "high40"),
        ("stress", "ground"),
    ]:
        row = replay(panel, sensor, actor, est, config)
        print(row, flush=True)
        report.append(row)
    pd.DataFrame(report).to_csv(DOCS / "field-audit.csv", index=False)
