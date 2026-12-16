"""The near-term lift map: a small network from weather feeds to expected updrafts on a 1 km grid."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import feeds

MODEL = Path(__file__).resolve().parents[2] / "models/world/lift.pt"


def scaled(x):
    """Usable climb (m/s, cell average) to the pilot's map scale, which tames the rare very strong cells."""
    return np.log1p(x / feeds.UNIT)


def unscaled(y):
    return feeds.UNIT * np.expm1(y)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.SiLU())

    def forward(self, x):
        return self.f(x)


class LiftMap(nn.Module):
    """Usable climb in each cell now and 10 minutes ahead, on the `scaled` log scale."""

    def __init__(self, width=24):
        super().__init__()
        self.width = width
        self.a = Block(feeds.CHANNELS, width)
        self.b = Block(width, 2 * width)
        self.c = Block(2 * width, 2 * width)
        self.d = Block(3 * width, width)
        self.out = nn.Conv2d(width, 2, 1)
        self.pool, self.up = nn.AvgPool2d(2), nn.Upsample(scale_factor=2, mode="bilinear")

    def forward(self, x):
        a = self.a(x)
        b = self.b(self.pool(a))
        c = self.c(b) + b
        return self.out(self.d(torch.cat((a, self.up(c)), 1)))


class Estimator:
    def __init__(self, model, device="cuda", drop=(), batch=512):
        self.model, self.device, self.drop, self.batch = model.to(device).eval(), device, list(drop), batch

    @torch.no_grad()
    def maps(self, maps):
        out = []
        for k in range(0, len(maps), self.batch):
            x = torch.as_tensor(maps[k : k + self.batch], device=self.device).float()
            if self.drop:
                x = x.clone()
                x[:, self.drop] = 0.0
            out.append(self.model(x))
        return torch.cat(out)

    def __call__(self, fleet, due=slice(None)):
        return self.maps(fleet.maps[due]).cpu().numpy()


class Perfect:
    """The true lift map. For teachers and upper bounds only."""

    needs_truth = True

    def __call__(self, fleet, due=slice(None)):
        return scaled(fleet.truth[due])


def load(path=None, device="cuda", **kw):
    z = torch.load(path or MODEL, map_location=device, weights_only=True)
    m = LiftMap(z["width"])
    m.load_state_dict(z["weights"])
    return Estimator(m, device, **kw)


def save(model, path, run=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(width=model.width, weights={k: v.cpu() for k, v in model.state_dict().items()}, run=run or {}), path)
