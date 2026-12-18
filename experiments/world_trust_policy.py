"""Three independent ways to use a frozen Predictive forecast during Core cruise."""

import numpy as np
import torch
import world_sense as W
import world_visual_predict as P
from numba import njit
from torch import nn
from world_routes_camera import Optics

from soaring_rl.world import cockpit
from soaring_rl.world import flight as f

ANGLE = P.TRACKS
FIELDS = cockpit.SLICES["fields"].start
LD = cockpit.NAMES.index("ld")
ARMS = ("confidence", "online", "risk")


def head(width):
    return nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1))


def summary(pred, offset):
    mean = pred[..., 0]
    chance = 1 / (1 + np.exp(-np.clip(pred[..., 1], -40, 40)))
    energy = mean + 1.5 * chance
    benefit = energy.mean(2) + 0.45 * energy.max(2)
    cost = 0.58 * ANGLE**2 + 0.40 * (ANGLE - offset[:, None]) ** 2
    return mean, chance, benefit, cost


def choices(scores, offset):
    r = np.arange(len(offset))
    cur = np.argmin(abs(ANGLE - offset[:, None]), axis=1)
    best = scores.argmax(1)
    return r, cur, best, scores[r, best] - scores[r, cur]


def track_features(obs, age, coverage, eta, mean, chance):
    # One row per track. The pilot gets the observed fraction of occupied sectors,
    # never the fraction of sectors hidden by the experiment.
    o = np.column_stack(
        (age / 4, coverage, obs[:, [12, 19, 20, 38, P.FORECAST + 1, P.FORECAST + 4, P.WIND + 2]])
    )
    q = np.stack(
        [
            mean.mean(2),
            mean.max(2),
            mean.min(2),
            mean.std(2),
            chance.mean(2),
            chance.max(2),
            chance.std(2),
            eta[..., -1] / 150,
        ],
        axis=2,
    )
    return np.concatenate(
        [q, np.broadcast_to(o[:, None], (*mean.shape[:2], o.shape[1]))], axis=2
    ).astype(np.float32)


def gate_features(x, offset, score):
    r, c, j, advantage = choices(score, offset)
    return np.column_stack(
        (
            x[r, j],
            x[r, j, :8] - x[r, c, :8],
            advantage,
            abs(ANGLE[j] - offset),
            np.abs(ANGLE[j]),
            np.abs(offset),
            score.std(1),
        )
    ).astype(np.float32)


def recovery(obs, eta, lower):
    """Projected reserve and field margin at the end of the track under lower-tail air."""
    ld = np.clip(40 * (1 + obs[:, LD : LD + 1]), 12, 65)
    fields = obs[:, FIELDS : FIELDS + 12].reshape(-1, 3, 4)
    x, y = (5000 * np.arctanh(np.clip(fields[:, :, k], -0.999, 0.999)) for k in (0, 1))
    old = 250 + 400 * np.arctanh(np.clip(fields[:, :, 3], -0.999, 0.999))
    d = np.hypot(
        x[:, None] - 4000 * np.cos(ANGLE)[:, None], y[:, None] - 4000 * np.sin(ANGLE)[:, None]
    )
    # Charge for the change in field distance, retaining already measured wind effects.
    field = (old[:, None] + (np.hypot(x, y)[:, None] - d) / (0.7 * ld[:, :, None])).max(2)
    change = eta[..., -1] * lower - 4000 / ld
    return obs[:, 12:13] * 1000 + change - 300, field + change - 200


def risk_score(benefit, cost, obs, eta, mean, lower):
    reserve, alternate = recovery(obs, eta, lower)
    scarcity = np.clip((1050 - 1000 * obs[:, 12:13]) / 700, 0, 1)
    spread = np.maximum(0, mean.mean(2) - lower)
    exposure = np.clip(-reserve / 250, 0, 2) + 0.6 * np.clip(-alternate / 250, 0, 2)
    return benefit - cost - (0.10 + 0.45 * scarcity) * spread - 0.25 * exposure


@njit(cache=True)
def update_matches(queue, evidence, st, netto, typical):
    """Resolve each old forecast at its ETA once. Use the closest matched target per tick."""
    n = 0
    for i in range(len(queue)):
        evidence[i] *= 0.973
        best = 210.0
        pred = 0.0
        for j in range(queue.shape[1]):
            row = queue[i, j]
            if row[0] <= 0:
                continue
            row[0] -= W.SECONDS
            if row[0] > W.SECONDS / 2:
                continue
            row[0] = 0
            for k in range(7):
                d = np.hypot(row[1 + k * 3] - st[i, f.S_GX], row[2 + k * 3] - st[i, f.S_GY])
                if d < best:
                    best = d
                    pred = row[3 + k * 3]
        if best < 210:
            n += 1
            x = max(-1.5, min(1.5, pred - typical))
            evidence[i, 0] += x * max(-3.0, min(3.0, netto[i] - typical))
            evidence[i, 1] += x * x
    return n


class Calibration:
    """Exponentially discounted regression, regularized toward a training-climate prior."""

    def __init__(self, n, prior):
        self.typical, self.slope, self.strength = prior
        self.queue = np.zeros((n, 10, 22))
        self.evidence = np.zeros((n, 2))
        self.matches = self.index = 0

    def reset(self, ended):
        self.queue[ended] = 0
        self.evidence[ended] = 0

    def update(self, st, obs):
        self.matches += update_matches(self.queue, self.evidence, st, obs[:, 19] * 3, self.typical)
        self.index = (self.index + 1) % 10

    def issue(self, ids, st, course, eta, mean):
        # Use a common 1 km ETA for the seven nearby rays. Never use the new
        # forecast when matching the instrument reading from this tick.
        east, north = course[ids, 0:1], course[ids, 1:2]
        row = self.queue[ids, self.index]
        row[:, 0] = eta[:, 3, 1]
        row[:, 1::3] = st[ids, f.S_GX, None] + 1000 * (east * np.cos(ANGLE) + north * np.sin(ANGLE))
        row[:, 2::3] = st[ids, f.S_GY, None] + 1000 * (north * np.cos(ANGLE) - east * np.sin(ANGLE))
        row[:, 3::3] = mean[:, :, 1]
        self.queue[ids, self.index] = row
        xy, xx = self.evidence[ids].T
        return np.clip((xy + self.strength * self.slope) / (xx + self.strength), 0, 1.25)


def adjustment(scores, offset):
    _, _, j, advantage = choices(scores, offset)
    return np.clip(advantage * 2.5, 0, 0.85) * np.clip(ANGLE[j] - offset, -0.36, 0.36)


class Pilot(W.Flyer):
    def __init__(self, base, model, params, arm, scene, device="cuda"):
        super().__init__(base, device)
        self.arm, self.model, self.scene = arm, model, scene
        self.camera = self.cal = None
        self.prior = params["prior"]
        self.proposals = self.changed = self.different = 0
        if arm != "online":
            self.net = head(params[arm]["width"])
            self.net.load_state_dict(params[arm]["state"])
            self.net.eval()

    def estimate(self, x):
        return self.net(torch.from_numpy(x)).squeeze(-1).numpy()

    @torch.no_grad()
    def __call__(self, obs, flt):
        kind, act = super().__call__(obs, flt)
        if self.camera is None:
            self.camera = Optics(flt.n, self.scene)
            if self.arm == "online":
                self.cal = Calibration(flt.n, self.prior)
        clouds = self.camera.read(flt, obs)
        if self.cal is not None:
            self.cal.update(flt.st, obs)
        ids = P.eligible(kind, act, obs, clouds)
        if not len(ids):
            return kind, act
        x = P.features(ids, obs, flt.st, clouds)
        eta = x[..., 1] * 150
        pred = self.model(torch.as_tensor(x, device=self.device)).cpu().numpy()
        offset = act[ids, 0]
        mean, chance, benefit, cost = summary(pred, offset)
        score = benefit - cost
        original = adjustment(score, offset)
        if self.arm == "online":
            scale = self.cal.issue(ids, flt.st, flt.course(), eta, mean)
            delta = adjustment(benefit * scale[:, None] - cost, offset)
        else:
            age = clouds[ids, :, 5].max(1)
            coverage = (clouds[ids, :, 2] > 0).mean(1)
            tracks = track_features(obs[ids], age, coverage, eta, mean, chance)
            if self.arm == "confidence":
                delta = original * (self.estimate(gate_features(tracks, offset, score)) > 0)
            elif self.arm == "risk":
                lower = self.estimate(tracks)
                delta = adjustment(risk_score(benefit, cost, obs[ids], eta, mean, lower), offset)
            else:
                raise ValueError(self.arm)
        self.proposals += int((original != 0).sum())
        self.changed += int((delta != 0).sum())
        self.different += int((np.abs(delta - original) > 0.001).sum())
        act[ids, 0] += delta
        return kind, act

    def reset(self, ended):
        super().reset(ended)
        self.camera.reset(ended)
        if self.cal is not None:
            self.cal.reset(ended)
