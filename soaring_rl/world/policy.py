"""Pilot networks: a small actor that sees only cockpit inputs, and a critic used only in training."""

import math

import numpy as np
import torch
from torch import nn

from . import cockpit
from . import flight as f

KINDS = 4
PARTS = 5  # heading offset, MacCready, bank, core shift ahead, core shift right
# Which continuous parts matter for each kind of plan.
USED = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.float32)
CENTRE = np.array([0.0, 1.3, 0.66, 0.0, 0.0])
SCALE = np.array([0.8, 1.2, 0.14, 50.0, 50.0])
LOW = np.array([-2.7, 0.0, 0.40, -150.0, -150.0])
HIGH = np.array([2.7, 5.0, 0.95, 150.0, 150.0])


def mlp(sizes, out):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(a, b), nn.SiLU()]
    last = nn.Linear(sizes[-1], out)
    return nn.Sequential(*layers, last)


class Pilot(nn.Module):
    def __init__(self, width=cockpit.WIDTH, hidden=(384, 256, 192), extra=0, memory=0, aux=0, critic=(512, 384, 256)):
        super().__init__()
        self.config = dict(width=width, hidden=tuple(hidden), extra=extra, memory=memory, aux=aux, critic=tuple(critic))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.register_buffer("mask", torch.ones(width))
        self.register_buffer("ret_std", torch.ones(()))
        self.memory = memory
        if memory:
            self.squash = nn.Sequential(nn.Linear(width, hidden[0]), nn.SiLU())
            self.gru = nn.GRUCell(hidden[0], memory)
            self.actor = mlp((hidden[0] + memory, *hidden[1:]), KINDS + PARTS)
        else:
            self.actor = mlp((width, *hidden), KINDS + PARTS)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.05)
            self.actor[-1].bias.zero_()
            self.actor[-1].bias[:KINDS] = torch.tensor([2.0, 0.0, 0.0, -2.0])
        self.log_std = nn.Parameter(torch.full((PARTS,), -0.7))
        self.critic = mlp((width + extra, *critic), 1)
        self.aux = nn.Linear(hidden[-1], aux) if aux else None

    def normal(self, obs):
        return ((obs - self.mean) / self.std).clamp(-6, 6) * self.mask

    def heads(self, obs, state=None):
        x = self.normal(obs)
        if self.memory:
            h = self.squash(x)
            state = self.gru(h, state)
            x = torch.cat((h, state), -1)
        body = self.actor[:-1](x)
        out = self.actor[-1](body)
        return out[..., :KINDS], out[..., KINDS:], state, body

    def value(self, obs, extra=None):
        x = self.normal(obs)
        if self.config["extra"]:
            x = torch.cat((x, extra), -1)
        return self.critic(x).squeeze(-1)

    def act(self, obs, state=None, greedy=False):
        logits, mu, state, _ = self.heads(obs, state)
        if greedy:
            return logits.argmax(-1), mu, None, state
        kind = torch.distributions.Categorical(logits=logits).sample()
        raw = mu + self.log_std.exp() * torch.randn_like(mu)
        return kind, raw, self.log_prob(logits, mu, kind, raw), state

    def log_prob(self, logits, mu, kind, raw):
        s = self.log_std.exp()
        each = -0.5 * ((raw - mu) / s) ** 2 - self.log_std - 0.5 * math.log(2 * math.pi)
        used = USED.to(mu.device)[kind]
        return torch.log_softmax(logits, -1).gather(-1, kind[..., None]).squeeze(-1) + (each * used).sum(-1)

    def entropy(self, logits):
        p = torch.softmax(logits, -1)
        kinds = -(p * torch.log_softmax(logits, -1)).sum(-1)
        used = (p[..., None] * USED.to(p.device)).sum(-2)
        return kinds + 0.15 * ((self.log_std + 1.419) * used).sum(-1)


def plans(kind, raw, fleet):
    """Network outputs to autopilot plans. Core shifts are ahead and right of the line to the next point."""
    a = np.clip(CENTRE + SCALE * raw.astype(float), LOW, HIGH)
    s = fleet.st
    k = s[:, f.S["idx"]].astype(int)
    r = np.arange(len(s))
    dx, dy = fleet.wx[r, k] - s[:, f.S["gx"]], fleet.wy[r, k] - s[:, f.S["gy"]]
    d = np.hypot(dx, dy) + 1e-6
    ax, ay = dx / d, dy / d
    ahead, right = a[:, 3].copy(), a[:, 4].copy()
    a[:, 3], a[:, 4] = ahead * ax + right * ay, ahead * ay - right * ax
    return kind.astype(np.int64), a


def encode(act, fleet):
    """Inverse of `plans`, for imitation."""
    a = np.array(act, float)
    return ((np.clip(a, LOW, HIGH) - CENTRE) / SCALE).astype(np.float32)


def load(path, device="cpu"):
    z = torch.load(path, map_location=device, weights_only=True)
    p = Pilot(**z["config"])
    p.load_state_dict(z["weights"])
    return p.to(device).eval(), z.get("run", {})


def plain(v):
    """Plain Python values, so checkpoints load with weights_only."""
    if isinstance(v, dict):
        return {k: plain(q) for k, q in v.items()}
    if isinstance(v, list | tuple):
        return [plain(q) for q in v]
    return v.item() if hasattr(v, "item") else v


def save(pilot, path, run=None):
    torch.save(dict(config=pilot.config, weights={k: v.cpu() for k, v in pilot.state_dict().items()}, run=plain(run or {})), path)
