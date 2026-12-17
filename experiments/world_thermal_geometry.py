"""Conditional lift for different turn radii based on the Core finder embedding."""

import numpy as np
import torch
import world_sense as W
from torch import nn
from world_thermal import OUT, SEEDS

from soaring_rl.world import flight as f
from soaring_rl.world.gliders import G

RADII = (65.0, 95.0, 130.0, 170.0)


def features(flt, idx):
    enc = flt.centre
    i = torch.as_tensor(idx, device=enc.device)
    z = enc.net[0].embed(enc.ctx[0][i], enc.ctx[1][i])
    s = flt.st[idx]
    delta = np.stack([s[:, f.S_EX] - s[:, f.S_GX], s[:, f.S_EY] - s[:, f.S_GY]], 1) / 150
    return torch.cat((z, torch.as_tensor(delta, dtype=z.dtype, device=z.device)), 1)


def model():
    return nn.Sequential(
        nn.Linear(98, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, 36)
    )


def train(seed, data):
    torch.manual_seed(seed)
    x, y, les = data
    net = model().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(24):
        for j in torch.randperm(len(x), device=x.device).split(1024):
            yhat = net(x[j]) * 3
            truth = y[j].flatten(1)
            delta = yhat - truth
            loss = delta.square().mean() + 2 * (delta - delta.mean(1, keepdim=True)).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(net.cpu().state_dict(), OUT / f"geometry-{seed}.pt")


def choices(s, p, bank, lift):
    """Estimate the flown radius at each bank, interpolating measured lift minus turning sink."""
    rho = 1.225 * np.exp(-s[:, f.S_GH] / 9200)
    mass, area = p[:, f.P_D_MASS], p[:, f.P_AREA]
    a = rho * area * p[:, f.P_D_CD0] / (2 * mass * G)
    b = 2 * p[:, f.P_D_K] * mass * G / (rho * area)
    level = np.maximum(
        1.22 * np.sqrt(2 * mass * G / (rho * area * p[:, f.P_CLMAX])), 0.8 * (b / a) ** 0.25
    )
    phi = np.clip(bank[:, None] + np.array([-0.11, 0, 0.11]), 0.40, 0.95)
    n = 1 / np.cos(phi)
    v = level[:, None] * np.sqrt(n)
    radii = v * v / (G * np.tan(phi))
    drag = a[:, None] * v**3 + b[:, None] * n**2 / v
    cost = 0.8 * np.abs(phi - bank[:, None])
    j = np.clip(np.searchsorted(RADII, radii), 1, 3)
    grid = np.array(RADII)
    w = np.clip((radii - grid[j - 1]) / (grid[j] - grid[j - 1]), 0, 1)
    rows = np.arange(len(j))[:, None]
    net = (1 - w[..., None]) * lift[rows, :, j - 1] + w[..., None] * lift[rows, :, j]
    off = 55 * (np.indices((3, 3)).reshape(2, 9).T - 1)
    val = net - (drag + cost)[..., None] - 0.003 * np.linalg.norm(off, axis=1)
    best = val.reshape(len(j), 27).argmax(1)
    return phi[np.arange(len(j)), best // 9], off[best % 9]


class Adaptive(W.Flyer):
    def __init__(self, p, seed):
        super().__init__(p)
        self.net = model()
        self.net.load_state_dict(
            torch.load(OUT / f"geometry-{seed}.pt", map_location="cpu", weights_only=True)
        )
        self.net.cuda().eval()

    @torch.no_grad()
    def __call__(self, obs, flt):
        k, a = super().__call__(obs, flt)
        idx = np.flatnonzero(
            ((k == 1) | (k == 2)) & (obs[:, 26] + obs[:, 27] > 0.5) & (obs[:, 29] >= 0.2)
        )
        if len(idx):
            z = self.net(features(flt, idx)).cpu().numpy().reshape(-1, 9, 4) * 3
            bank, d = choices(flt.st[idx], flt.pr[idx], a[idx, 2], z)
            a[idx, 2] = bank
            a[idx, 3:] = np.clip(a[idx, 3:] + d, -150, 150)
        return k, a


if __name__ == "__main__":
    torch.set_num_threads(1)
    streams = {}
    for seed in SEEDS:
        with np.load(OUT / f"training-{seed}.npz") as file:
            streams[seed] = [
                torch.tensor(file[k], device="cuda", dtype=torch.float32)
                for k in ("hist", "labels", "les")
            ]
    for seed in SEEDS:
        train(seed, [torch.cat([v[i] for s, v in streams.items() if s != seed]) for i in range(3)])
        print("geometry trained", seed)
