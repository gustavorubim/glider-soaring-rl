"""Score a packaged World pilot on validation flights using its own observation settings."""

import argparse
import json

import torch
import world_sense as sense
from world_sense_centre import Mapped
from world_tools import Network, by_condition, fly

from soaring_rl.world import cockpit, fleet, lift
from soaring_rl.world.policy import load


def packaged(name="core", device="cpu"):
    """The pilot and the settings it needs. Fly `core` with world_sense.fly, which runs its centre finder."""
    directory = fleet.ROOT / "models/world"
    if name == "core":
        # The finder's settings are locked in docs/world/sensing/freeze.json.
        return sense.Flyer(sense.load(directory / "core.pt", device)[0], device), dict(
            every=24, estimator=lift.load(directory / "lift.pt", device), centring=dict(miss=1.0),
            centre=Mapped(directory / "core-finder.pt", device, hold=0.5),
        )  # fmt: skip
    model, run = load(directory / f"{name}.pt", device)
    if run["map"] == "none":
        if torch.count_nonzero(model.mask[cockpit.SLICES["map"]]):
            raise ValueError("No-map actor has unmasked map inputs")
        estimator = None
    elif run["map"] == "learned":
        estimator = lift.load(directory / "lift.pt", device)
    else:
        raise ValueError("Unsupported cockpit map")
    return Network(model, device), dict(
        seconds=run["seconds"], every=round(run["every"] * 10 / run["seconds"]), estimator=estimator
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", choices=["core", "wide", "no-map", "pilot"], default="core")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--count", type=int, default=4096)
    a = p.parse_args()
    if not 1 <= a.count <= 4096:
        p.error("Count must be between 1 and 4096")
    torch.set_num_threads(1)
    pilot, settings = packaged(a.pilot, a.device)
    first = 980000000
    d = (sense.fly if a.pilot == "core" else fly)(
        pilot, range(first, first + a.count), n=1536, split="val", shift=float(a.stress), **settings
    )
    print(
        json.dumps(
            dict(
                pilot=a.pilot,
                device=a.device,
                stress=a.stress,
                first=first,
                count=a.count,
                overridden_pct=round(100 * (d.overrides > 0).mean(), 2),
            )
        )
    )
    table = by_condition(d if "ret" in d else d.assign(ret=float("nan"))).dropna(axis=1, how="all")
    print(table.rename(columns={"crash": "field_miss"}).round(2).to_string())


if __name__ == "__main__":
    main()
