"""Sample Core cruise decisions once for all three fits. Only this module sees hidden labels."""

import argparse
import time

import numpy as np
import torch
import world_routes as R
import world_sense as W
import world_thermal as T
import world_visual_predict as P
from world_routes_camera import Optics
from world_routes_train import stream
from world_visual_fit import labels

from soaring_rl.world import flight as f

OUT = R.OUT.parent / "trust"


@torch.no_grad()
def collect(seed):
    path = OUT / f"samples-{seed}.npz"
    if path.exists():
        return
    t0 = time.monotonic()
    R.predictor(seed)
    rng = np.random.default_rng(3020 + seed)
    actor = W.Flyer(W.load(T.parent(seed))[0])
    model = P.load(seed)
    flt = stream(seed, 1024, 11_000_000_000)
    cam = Optics(flt.n, "train")
    batches = []
    for step in range(512):
        obs = flt.observe()
        kind, act = actor(obs, flt)
        clouds = cam.read(flt, obs)
        if step % 3 != 2:
            ids = P.eligible(kind, act, obs, clouds)
            if len(ids):
                ids = rng.choice(ids, min(160, len(ids)), replace=False)
                x = P.features(ids, obs, flt.st, clouds)
                pred = model(torch.as_tensor(x, device="cuda")).cpu().numpy()
                y = labels(
                    ids, flt.st, flt.pr, flt.sky, flt.book.W, flt.vol, flt.meta, flt.course(), x
                )
                days = flt.book.day[flt.pr[ids, f.P_DAY].astype(int)].astype(int)
                batches.append(
                    dict(
                        pred=pred,
                        y=y,
                        eta=x[..., 1] * 150,
                        obs=obs[ids].copy(),
                        offset=act[ids, 0].copy(),
                        day=days,
                        age=clouds[ids, :, 5].max(1),
                        coverage=(clouds[ids, :, 2] > 0).mean(1).astype(np.float32),
                    )
                )
        _, ended = flt.step(kind, act)
        cam.reset(ended)
        flt.finish()
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    if not all(np.isfinite(v).all() for v in data.values()) or not set(data["day"] // 10000) <= {
        2023,
        2024,
    }:
        raise ValueError("Training data")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as fh:
        np.savez(fh, **data)
    temp.replace(path)
    print(seed, len(data["y"]), "snapshots", round(time.monotonic() - t0, 1), "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in R.SEEDS[args.worker :: args.workers]:
        collect(s)
