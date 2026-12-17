"""Exploratory 2 x 2 analysis of turbulence on the same validation tasks only."""

import json
import time
from pathlib import Path

import pandas as pd
import torch
from world_frontier_flights import COUNT, FIRST, configuration, identity, read
from world_frontier_map import OUT
from world_frontier_report import derive
from world_frontier_train import parent
from world_frontier_weather import DOCS
from world_tools import Network, fly
from world_transfer import SEEDS, digest
from world_transfer_report import compare, metrics

from soaring_rl.world import lift
from soaring_rl.world.policy import load


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cfg = configuration("val")
    est = lift.load()
    directory = OUT / "rough"
    directory.mkdir(exist_ok=True)
    data, rows, receipts = {}, {}, {}
    for seed in SEEDS:
        for panel in ("normal", "stress"):
            ref = OUT / "val" / panel / f"wide-{seed}.csv"
            until = time.monotonic() + 1200
            while not ref.with_suffix(".json").exists():
                if time.monotonic() > until:
                    raise TimeoutError(ref)
                time.sleep(10)
            before = identity(cfg, "val", panel, "wide", seed)
            base = derive(read(ref, before))
            settings = dict(
                shift=float(panel == "stress"), tune=dict(rough=2.5 if panel == "normal" else 0.4)
            )
            path = directory / f"{panel}-{seed}.csv"
            meta = path.with_suffix(".json")
            info = dict(before, changes=settings, code=digest(Path(__file__)))
            if not path.exists() or not meta.exists():
                d = fly(
                    Network(load(parent(seed))[0]),
                    range(FIRST["val"], FIRST["val"] + COUNT),
                    n=1536,
                    split="val",
                    estimator=est,
                    seconds=10,
                    every=24,
                    **settings,
                )
                d.to_csv(path, index=False)
                meta.write_text(json.dumps(dict(info, csv=digest(path))))
            if json.loads(meta.read_text()) != dict(info, csv=digest(path)):
                raise ValueError(f"Stale {path}")
            d = pd.read_csv(path)
            if d.isna().any().any() or not d.outcome.isin((1, 2, 3, 4)).all():
                raise ValueError(f"Incomplete {path}")
            done = d.outcome == 1
            modified = d.assign(
                finish=done,
                reserve=done & (d.low >= 300),
                field=d.outcome == 2,
                no_field=d.outcome == 3,
                timeout=d.outcome == 4,
                override=d.overrides > 0,
                speed=3600 * d.km / d.seconds,
                circle=d.circle_s / 60,
            )
            # Keep the sign fixed throughout: rough minus smooth.
            data.setdefault(panel, []).append(
                (modified, base) if panel == "normal" else (base, modified)
            )
            rows[path.stem] = metrics(modified)
            receipts[path.stem] = dict(
                settings=settings, changed=digest(path), original=digest(ref)
            )
            print(seed, panel, rows[path.stem]["finish"], flush=True)
    comparisons = {p: compare(pairs) for p, pairs in data.items()}
    print({p: stats["finish"] for p, stats in comparisons.items()})
    (DOCS / "turbulence.json").write_text(
        json.dumps(
            dict(scores=rows, rough_minus_smooth=comparisons, receipts=receipts),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
