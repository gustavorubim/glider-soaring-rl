"""Fresh validation-seed examples, synchronized in time and matched to scored flights."""

import argparse
import json

import numpy as np
import torch
from PIL import Image
from world_frontier_divergence import Trace, summarize
from world_frontier_flights import FIRST, LOCK, configuration, identity, read
from world_frontier_map import OUT, estimator, filename
from world_frontier_train import target
from world_frontier_weather import DOCS
from world_media import TITLES, H, Scene, W, record, verify_replay, write
from world_tools import Network, fly
from world_transfer import digest

from soaring_rl.world import fleet, lift
from soaring_rl.world.policy import load

LABELS = dict(
    wide="Wider baseline",
    extra="Extra PPO",
    blind="No lift map",
    prob="Probability map",
    thermal="Thermal reward",
    both="Map and reward",
)
FOLDER = DOCS / "demo"


def setup(arm):
    path = target(arm, 4)
    model, run = load(path)
    if arm in ("prob", "both"):
        if run["map_sha"] != digest(filename(4)):
            raise ValueError("Wrong estimator")
        est = estimator(filename(4))
    else:
        est = None if arm == "blind" else lift.load()
    return model, dict(estimator=est, split="val", shift=1.0, every=24, seconds=10)


def modes(winner):
    cfg = configuration("val")
    traces = []
    for arm in ("wide", winner):
        key = identity(cfg, "val", "stress", arm, 4)
        prior = read(OUT / "val" / "stress" / f"{arm}-4.csv", key)
        a = Trace(target(arm, 4), FIRST["val"])
        _, kw = setup(arm)
        d = fly(a, prior.seed, n=1536, **kw)
        a.ok = prior.outcome.to_numpy() == 1
        a.match = (d.outcome == prior.outcome).to_numpy() & np.isclose(
            d.seconds, prior.seconds, atol=0.01, rtol=0
        )
        print(arm, "same result and time", int(a.match.sum()), flush=True)
        traces.append(a)
    summarize(*traces, filename="validation-modes.csv")


def animate(kind, seed, chosen):
    scenes = []
    manifest = {}
    for arm, (model, kw) in chosen.items():
        pilot = Network(model)
        path = FOLDER / f"{kind}-{arm}.csv"
        d = fly(pilot, [seed], n=1, **kw)
        d.to_csv(path, index=False)
        recorded = record(Network(model), seed, **kw)
        r = recorded["result"]
        receipt = verify_replay(path, r)
        manifest[arm] = dict(result=r, scored=receipt, weights=digest(target(arm, 4)))
        scenes.append(Scene(recorded, LABELS[arm], TITLES[r["condition"]]))
    if (manifest["wide"]["result"]["outcome"] == 1) != (kind == "loss") or (r["outcome"] == 1) != (
        kind == "gain"
    ):
        raise ValueError("Standalone result changed direction")
    ticks = np.linspace(0, max(scene.n for scene in scenes) - 1, 130, dtype=int)
    for scene in scenes:
        scene.focus = None
        scene.ticks = np.minimum(ticks, scene.n - 1)
    frames = []
    for i in range(len(ticks)):
        frame = Image.new("P", (2 * W, H))
        frame.putpalette(scenes[0].palette.getpalette())
        for j, scene in enumerate(scenes):
            frame.paste(scene.draw(i), (j * W, 0))
        frames.append(frame)
    write(frames, FOLDER / f"{kind}.gif", [750] + [105] * (len(ticks) - 2) + [2600])
    return manifest


def demos(winner):
    FOLDER.mkdir(exist_ok=True, parents=True)
    chosen = {arm: setup(arm) for arm in ("wide", winner)}
    pool = {}
    for arm, (model, kw) in chosen.items():
        pool[arm] = fly(Network(model), range(975000000, 975000128), n=128, **kw)
    a, b = pool.values()
    manifest = dict(
        split="val",
        shift=1.0,
        seed_start=975000000,
        pool_size=len(a),
        every=24,
        seconds=10,
        winner=winner,
        weather=digest(fleet.WEATHER),
    )
    for kind, x, y in (("gain", b, a), ("loss", a, b)):
        choices = x[(x.outcome == 1) & (y.outcome != 1)]
        if choices.empty:
            raise ValueError(kind)
        for seed in choices.seed:
            try:
                manifest[kind] = animate(kind, int(seed), chosen)
                break
            except ValueError as e:
                print(seed, e, flush=True)
        else:
            raise ValueError("Could not verify replay")
    (FOLDER / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["modes", "demo"])
    args = p.parse_args()
    lock = json.loads(LOCK.read_text())
    with torch.no_grad():
        (modes if args.stage == "modes" else demos)(lock["winner"])
