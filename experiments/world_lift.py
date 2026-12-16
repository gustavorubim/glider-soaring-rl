"""Train and score the near-term lift map (roadmap step 5, experiments E4 and E5).

Usage: world_lift.py collect | train | score
"""

import json
import sys
import time

import numpy as np
import torch
from world_les import library
from world_tools import Classic

from soaring_rl.world import feeds, fleet, lift

DATA = fleet.ROOT / "experiments/results/world/lift"
INPUTS = {"image": [0, 1, 2], "land": [3], "own track": [4, 5], "forecast": list(range(6, 13))}


def collect(name, split, n, first, les, condition=None, regions=None, envs=2048):
    """Fly the conventional pilot and keep what the feeds showed next to the hidden answer."""
    volumes = library("train" if split == "train" else "val") if les else None
    flt = fleet.Fleet(envs, seed=first, reward=dict(fleet.REWARD), split=split, volumes=volumes, les=les, condition=condition, regions=regions)
    pilot = Classic(use_map=False)
    x, y, c = [], [], []
    warm = 30
    while sum(map(len, x)) < n:
        for _ in range(40 if warm else 25):
            flt.step(*pilot(flt.observe(), flt))
            flt.finish()
        warm = 0
        flt.look(truth=True)
        x.append(flt.maps.astype(np.float16))
        y.append((flt.truth / feeds.UNIT).astype(np.float16))
        c += [r["condition"] for r in flt.names]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / f"{name}.npz", x=np.concatenate(x)[:n], y=np.concatenate(y)[:n], c=np.array(c)[:n])
    print(name, n, flush=True)


def turn(x, y, k, flip):
    """Rotated and mirrored copies. Wind planes must turn with the map."""
    x, y = torch.rot90(x, k, (2, 3)).clone(), torch.rot90(y, k, (2, 3))
    u, v = x[:, 10].clone(), x[:, 11].clone()
    for _ in range(k):  # one step sends row to column: (east, north) -> (north, -east)
        u, v = v, -u
    if flip:
        x, y, u = x.flip(3), y.flip(3), -u.flip(2)
        v = v.flip(2)
    x[:, 10], x[:, 11] = u, v
    return x, y


def train(steps=12000, batch=512, width=24):
    parts = [np.load(DATA / f"{n}.npz") for n in ("train", "train-les")]
    x = torch.from_numpy(np.concatenate([p["x"] for p in parts])).cuda()
    y = torch.log1p(torch.from_numpy(np.concatenate([p["y"] for p in parts])).cuda())
    v = np.load(DATA / "val.npz")
    vx, vy = torch.from_numpy(v["x"]).cuda(), torch.log1p(torch.from_numpy(v["y"]).cuda().float())
    torch.manual_seed(0)
    m = lift.LiftMap(width).cuda()
    print("parameters", sum(p.numel() for p in m.parameters()), "examples", len(x))
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    best, t = 1e9, time.time()
    for k in range(steps):
        i = torch.randint(len(x), (batch,), device="cuda")
        a, b = turn(x[i].float(), y[i].float(), int(torch.randint(4, ())), bool(torch.randint(2, ())))
        loss = ((m(a) - b) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (k + 1) % 1000 == 0:
            with torch.no_grad():
                e = torch.stack([((m(vx[q : q + 1024].float()) - vy[q : q + 1024]) ** 2).mean() for q in range(0, len(vx), 1024)]).mean().item()
            print(k + 1, round(loss.item(), 5), round(e, 5), round(time.time() - t), flush=True)
            if e < best:
                best = e
                lift.save(m, lift.MODEL, dict(steps=k + 1, val=e))


def measures(p, y):
    """p, y: (n, 24, 24). How well does the map rank cells within one picture?"""
    a, b = p.reshape(len(p), -1), y.reshape(len(y), -1)
    r2 = 1 - ((a - b) ** 2).mean() / b.var()
    za, zb = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    within = (za * zb).sum() / np.sqrt((za**2).sum() * (zb**2).sum() + 1e-9)
    climb = lift.unscaled(b)
    top = np.take_along_axis(climb, a.argsort(1)[:, -29:], 1).mean()
    return dict(r2=float(r2), within=float(within), top5=float(top), average=float(climb.mean()), best5=float(np.sort(climb, 1)[:, -29:].mean()))


def score():
    out = {}
    est = lift.load()
    for name in ("val", "val-les", "kansas"):
        if not (DATA / f"{name}.npz").exists():
            continue
        z = np.load(DATA / f"{name}.npz")
        x, y, c = z["x"].astype(np.float32), np.log1p(z["y"].astype(np.float32)), z["c"]
        groups = {"all": np.ones(len(x), bool)} | ({k: c == k for k in np.unique(c) if (c == k).sum() > 150} if name == "val" else {})
        arms = {"lift map": est.maps(x).cpu().numpy()}
        for arm, gone in INPUTS.items():
            e = lift.Estimator(est.model, drop=gone)
            arms["without " + arm] = e.maps(x).cpu().numpy()
        arms["cloud picture only"] = np.stack([x[:, 0] * x[:, 7], x[:, 0] * x[:, 7]], 1)
        for g, m in groups.items():
            for arm, p in arms.items():
                for h in range(2):
                    out[f"{name}|{g}|{arm}|{h * 10} min"] = measures(p[m, h], y[m, h])
    for k, v in out.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    (fleet.ROOT / "docs/world").mkdir(exist_ok=True, parents=True)
    (fleet.ROOT / "docs/world/lift-map.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect("train", "train", 160_000, 500_000_000, 0.0)
        collect("train-les", "train", 40_000, 510_000_000, 1.0, envs=1024)
        collect("val", "val", 20_000, 520_000_000, 0.0)
        if (fleet.ROOT / "experiments/results/world/les/val-00.npy").exists():
            collect("val-les", "val", 8_000, 530_000_000, 1.0, envs=1024)
    elif sys.argv[1] == "train":
        train()
    else:
        score()
