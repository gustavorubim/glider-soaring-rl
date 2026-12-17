"""Imitate paired four-minute alternatives using only cockpit observations."""

import json

import numpy as np
import torch
import world_sense as W
from torch import nn
from world_thermal import DOCS, OUT, SEEDS

from soaring_rl.world import cockpit
from soaring_rl.world import flight as f

ACTIONS = ("core", "leave", "stay30", "stay60", "center", "bank")
TARGETS = ("opportunity", "best", "loss", "turnpoint", "progress", "stay_edge")


def model(n):
    return nn.Sequential(
        nn.Linear(cockpit.WIDTH, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, n)
    )


def load(kind, seed):
    save = torch.load(OUT / f"{kind}-{seed}.pt", weights_only=True, map_location="cuda")
    net = model(6 if kind == "predict" else 5).cuda()
    net.load_state_dict(save["net"])
    net.eval()
    return net, save["mean"], save["std"]


def infer(est, x):
    net, mean, std = est
    return net(((x - mean) / std).clamp(-5, 5))


def dataset(q, kind):
    if kind == "predict":
        x = q["obs"]
        y = q["targets"].copy()
        y[~q["turn"], -1] = np.nan
    else:
        x = q["obs"][q["turn"]]
        y = (q["values"][:, 1:] - q["values"][:, :1]) / 100
    return x, np.clip(y, -4, 4)


def fit(kind, seed, streams):
    torch.manual_seed(500 + seed)
    pairs = {k: dataset(v, kind) for k, v in streams.items()}
    x, y = [
        torch.as_tensor(np.concatenate(a), device="cuda")
        for a in zip(*(p for s, p in pairs.items() if s != seed), strict=True)
    ]
    mean, std = x.mean(0), x.std(0).clamp(min=0.05)
    net = model(y.size(1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(14):
        for j in torch.randperm(len(x), device="cuda").split(512):
            pred = infer((net, mean, std), x[j])
            loss = ((pred - y[j].nan_to_num()).square() * torch.isfinite(y[j])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(
        dict(net=net.cpu().state_dict(), mean=mean.cpu(), std=std.cpu()), OUT / f"{kind}-{seed}.pt"
    )
    x, y = pairs[seed]
    with torch.no_grad():
        z = infer(load(kind, seed), torch.as_tensor(x, device="cuda")).cpu().numpy()
    gain = 1 - np.nanmean((z - y) ** 2, 0) / np.maximum(np.nanvar(y, 0), 1e-8)
    return dict(rows=len(x), r2=gain.tolist(), mean=np.nanmean(y, 0).tolist())


class Departure(W.Flyer):
    def __init__(self, pilot, seed):
        super().__init__(pilot)
        self.est = load("fork", seed)
        self.left = None

    @torch.no_grad()
    def __call__(self, obs, flt):
        kind, act = super().__call__(obs, flt)
        if self.left is None:
            self.left = np.zeros(flt.n, int)
            self.cmd = np.zeros(flt.n, int)
        # A decision once established. The field guard remains downstream.
        circling = obs[:, 26] + obs[:, 27] > 0.5
        self.left[~circling] = 0
        ids = np.flatnonzero(
            circling
            & (obs[:, 29] >= 0.2)
            & (self.left == 0)
            & (obs[:, 12] > 0.55)
            & (kind != f.LAND)
        )
        if len(ids):
            val = infer(self.est, torch.as_tensor(obs[ids], device="cuda")).cpu().numpy()
            which = np.where(val.max(1) > 0.16, val.argmax(1) + 1, 0)
            self.cmd[ids] = which
            # Epoch counts include an explicit exit step for 30/60 second waits.
            self.left[ids] = np.array([0, 1, 4, 7, 3, 3])[which]
        on = (self.left > 0) & (kind != f.LAND)
        stop = on & (self.left == 1) & (self.cmd <= 3)
        stay = on & ~stop
        kind[stop] = f.CRUISE
        kind[stay] = np.where(obs[stay, 26] > 0.5, f.LEFT, f.RIGHT)
        act[stay & (self.cmd == 4), 3:] = 0
        j = stay & (self.cmd == 5)
        act[j, 2] = np.minimum(0.95, act[j, 2] + 0.12)
        self.left[on] -= 1
        return kind, act

    def reset(self, ended):
        self.left[ended] = 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    streams = {}
    for seed in SEEDS:
        with np.load(OUT / f"training-{seed}.npz") as file:
            streams[seed] = {k: file[k] for k in ("obs", "targets", "values", "turn", "les")}
    report = {"decisions": ACTIONS, "labels": TARGETS}
    for kind in ("fork", "predict"):
        report[kind] = {s: fit(kind, s, streams) for s in SEEDS}
        print(kind, report[kind][4])
    report["geometry_rows"] = sum(len(d["les"]) for d in streams.values())
    report["geometry_les"] = sum(int(d["les"].sum()) for d in streams.values())
    (DOCS / "teacher.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
