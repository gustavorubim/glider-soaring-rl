"""A seven-way PPO policy for cruise headings, sharing its encoder with a lift forecast."""

import numpy as np
import torch
import world_sense as W
import world_visual_predict as P
from torch import nn
from world_routes_camera import Optics


def inputs(ids, obs, st, clouds, act, device):
    """Only the same delayed point features as Predictive, instruments and Core's proposed track."""
    x = P.features(ids, obs, st, clouds)
    context = np.column_stack((act[ids, 0], obs[ids][:, [12, 19, 22, 38, 39, 40, 42]]))
    return torch.as_tensor(x, device=device), torch.as_tensor(
        context, device=device, dtype=torch.float32
    )


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = P.network()
        self.rank = nn.Sequential(nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)
        self.register_buffer("angles", torch.tensor(P.TRACKS, dtype=torch.float32))

    def cost(self, context):
        return 0.58 * self.angles.square() + 0.40 * (self.angles - context[:, :1]).square()

    def forward(self, x, context):
        pred = self.point(x)
        mean, chance = pred[..., 0], pred[..., 1].sigmoid()
        energy = mean + 1.5 * chance
        benefit = energy.mean(2) + 0.45 * energy.amax(2)
        offsets = self.angles - context[:, :1]
        features = torch.cat(
            (
                mean,
                chance,
                context[:, None, :].expand(-1, len(P.TRACKS), -1),
                self.angles[None, :, None].expand(len(x), -1, -1),
                offsets[..., None],
                offsets.abs()[..., None],
                x[:, :, :1, 17],
            ),
            dim=2,
        )
        residual = self.rank(features).squeeze(2)
        return (benefit + residual - self.cost(context)) / 0.14, pred


def apply_track(ids, act, choice):
    """The nearest bin means keep Core's proposal. All other bins make a bounded correction."""
    offset = act[ids, 0]
    keep = np.argmin(np.abs(offset[:, None] - P.TRACKS), axis=1)
    change = np.clip(P.TRACKS[choice] - offset, -0.36, 0.36)
    act[ids, 0] += np.where(choice == keep, 0.0, 0.70 * change)


def load(path, device="cuda"):
    model = Ranker()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return model.to(device).eval()


class Ranked(W.Flyer):
    def __init__(self, pilot, model, scene, device="cuda"):
        super().__init__(pilot, device)
        self.model = model
        self.scene = scene
        self.camera = None

    @torch.no_grad()
    def __call__(self, obs, flt):
        kind, act = super().__call__(obs, flt)
        if self.camera is None:
            self.camera = Optics(flt.n, self.scene)
        clouds = self.camera.read(flt, obs)
        ids = P.eligible(kind, act, obs, clouds)
        if len(ids):
            logits, _ = self.model(*inputs(ids, obs, flt.st, clouds, act, self.device))
            apply_track(ids, act, logits.argmax(1).cpu().numpy())
        return kind, act

    def reset(self, ended):
        self.camera.reset(ended)
