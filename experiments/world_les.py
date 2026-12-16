"""Build recorded large-eddy skies from real forecast days. Usage: world_les.py train 10 [first]"""

import json
import sys
import time

import numpy as np
import torch

from soaring_rl.world import air, fleet
from soaring_rl.world import flight as f
from soaring_rl.world.les import LES, scale_velocity

OUT = fleet.ROOT / "experiments/results/world/les"
EVERY = 30.0
SPIN = 3600.0
KEEP = 2400.0


def case(split, k):
    """Forecast values for one sky, spread over the range of soarable hours."""
    b = fleet.Book.load()
    pool = fleet.starts(split)
    q = np.random.default_rng([k, 7711, sum(map(ord, split))])
    order = np.argsort(b.wst[pool[:, 0], pool[:, 1]])
    i, h = pool[order[int((0.08 + 0.84 * ((k * 0.618034) % 1.0)) * len(order))]]
    c = b.W[i, 1, h, :, 8:16, 8:16].mean((1, 2))
    return q, int(i), int(h), c


def build(split, k):
    q, i, h, c = case(split, k)
    b = fleet.Book.load()
    zi = float(np.clip(c[f.ZI], 700, 3200))
    wst = float(c[f.WST])
    heat = float((wst**3) * 300 / 9.81 / zi * 1.15 * 1005)
    z = np.array([10, 780, 1480, 3050.0])

    def wind(x):
        return np.interp(x, z, c[[f.U0, f.U1, f.U2, f.U3]]), np.interp(x, z, c[[f.V0, f.V1, f.V2, f.V3]])

    n = 256
    land = np.array([[air.land(b.site[i] * 1.0, x * 100.0, y * 100.0) for x in range(n)] for y in range(n)])
    # Blend the far edge into the near one so the repeating map has no seam.
    r = np.clip(np.arange(n) - (n - 24), 0, 24) / 24
    land = land * (1 - r) + land[:, :1] * r
    land = land * (1 - r)[:, None] + land[:1] * r[:, None]
    sim = LES(n=n, zi=zi, heat=heat, moist=0.5 * heat, lcl=float(c[f.LCL]), wind=wind, land=land, seed=k + 100)
    t = time.time()
    sim.run(SPIN)
    w, cloud = sim.run(KEEP, every=EVERY)
    depth = sim.depth()
    info = dict(
        split=split, k=k, day=str(b.day[i]), region=str(b.region[i]), hour=h, zi=zi, depth=depth, heat=heat,
        lcl=float(c[f.LCL]), wstar=scale_velocity(heat, depth), dz=2 * sim.dz, cell=sim.dx, dt=EVERY,
        wind=float(np.hypot(c[f.U1], c[f.V1])), cloud=float(cloud.mean()), wall=time.time() - t,
        faster=float((SPIN + KEEP) / (time.time() - t)), shape=list(w.shape),
    )  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{split}-{k:02d}.npy", w)
    np.save(OUT / f"{split}-{k:02d}-cloud.npy", np.packbits(cloud, axis=-1))
    (OUT / f"{split}-{k:02d}.json").write_text(json.dumps(info, indent=1))
    torch.cuda.empty_cache()
    print({a: (round(v, 2) if isinstance(v, float) else v) for a, v in info.items()}, flush=True)


def library(split, limit=None):
    """Volumes and their (cell, dz, dt, depth, w*) rows, for Fleet(volumes=...)."""
    files = sorted(p for p in OUT.glob(f"{split}-[0-9][0-9].npy"))[:limit]
    info = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    vol = np.stack([np.load(p) for p in files])
    meta = np.array([[r["cell"], r["dz"], r["dt"], r["depth"], r["wstar"]] for r in info])
    return vol, meta


if __name__ == "__main__":
    split, n = sys.argv[1], int(sys.argv[2])
    for k in range(int(sys.argv[3]) if len(sys.argv) > 3 else 0, n):
        if not (OUT / f"{split}-{k:02d}.json").exists():
            build(split, k)
