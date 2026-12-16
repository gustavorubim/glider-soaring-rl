"""Soft actor-critic on the batched world, to compare with PPO at equal wall-clock time (roadmap E9).

Same inputs, actor, reward, skies, imitation start and validation flights as world_train.py. The plan
kind is categorical and its settings are Gaussian, so each has its own automatic temperature.
"""

import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from world_les import library
from world_tools import Network, by_condition, fly, summary
from world_train import EXTRA, OUT, SAFE, hidden, imitate

from soaring_rl.world import cockpit, fleet, lift
from soaring_rl.world.policy import CENTRE, HIGH, LOW, SCALE, USED, Pilot, load, plans, save

UNIT = 10.0  # rewards are divided by this


class Twin(nn.Module):
    """Two critics. Each scores all four plan kinds for the given settings."""

    def __init__(self, width, hidden=512):
        super().__init__()

        def one():
            layers, n = [], width
            for m in (hidden, hidden, 256):
                layers += [nn.Linear(n, m), nn.LayerNorm(m), nn.SiLU()]
                n = m
            return nn.Sequential(*layers, nn.Linear(n, 4))

        self.a, self.b = one(), one()

    def forward(self, x):
        return self.a(x), self.b(x)


class Replay:
    """Ring of whole fleet steps, so n-step targets need no second copy of the inputs."""

    def __init__(self, steps, n, device):
        self.T, self.n, self.at, self.full, self.dev = steps, n, 0, False, device
        half = dict(device=device, dtype=torch.float16)
        self.x, self.e = torch.zeros(steps, n, cockpit.WIDTH, **half), torch.zeros(steps, n, EXTRA, **half)
        self.a = torch.zeros(steps, n, 5, device=device)
        self.k = torch.zeros(steps, n, dtype=torch.long, device=device)
        self.r, self.d = torch.zeros(steps, n, device=device), torch.zeros(steps, n, device=device)

    def add(self, x, e, k, a, r, d):
        t = self.at
        self.x[t], self.e[t], self.k[t], self.a[t], self.r[t], self.d[t] = x, e, k, a, r, d
        self.at = (t + 1) % self.T
        self.full |= self.at == 0

    def size(self):
        return self.T if self.full else self.at

    def sample(self, batch, steps, gamma):
        i = torch.randint(self.size() - steps, (batch,), device=self.dev)
        t = (i + (self.at if self.full else 0)) % self.T
        g = torch.randint(self.n, (batch,), device=self.dev)
        ret, live = torch.zeros(batch, device=self.dev), torch.ones(batch, device=self.dev)
        for q in range(steps):
            u = (t + q) % self.T
            ret += gamma**q * live * self.r[u, g]
            live = live * (1 - self.d[u, g])
        u = (t + steps) % self.T
        return (
            self.x[t, g].float(), self.e[t, g].float(), self.k[t, g], self.a[t, g], ret,
            gamma**steps * live, self.x[u, g].float(), self.e[u, g].float(),
        )  # fmt: skip


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    reward = {**fleet.REWARD, **SAFE, "gamma": 0.9995}
    gamma = reward["gamma"]
    volumes = library("train") if a.les > 0 else None
    make = dict(reward=reward, estimator=lift.load(), volumes=volumes, les=a.les, every=24)
    flt = fleet.Fleet(a.envs, seed=1_000_000_000 + 50_000_000 * a.seed, **make)
    pilot = Pilot(extra=0, critic=(8,)).to(dev)
    began = time.time()
    imitate(pilot, flt, a, dev)
    # Training-only spread that depends on the situation. The flown pilot uses the mean.
    spread = nn.Linear(192, 5).to(dev)
    nn.init.zeros_(spread.weight)
    nn.init.constant_(spread.bias, a.log_std)
    q = Twin(cockpit.WIDTH + EXTRA + 5).to(dev)
    slow = copy.deepcopy(q).requires_grad_(False)
    opt_q = torch.optim.Adam(q.parameters(), a.lr_q)
    opt_pi = torch.optim.Adam([*pilot.actor.parameters(), *spread.parameters()], a.lr)
    log_al = torch.tensor([math.log(a.alpha), math.log(a.alpha / 10)], device=dev, requires_grad=True)  # kinds, settings
    opt_al = torch.optim.Adam([log_al], 1e-2)
    lo = torch.as_tensor((LOW - CENTRE) / SCALE, dtype=torch.float32, device=dev)
    hi = torch.as_tensor((HIGH - CENTRE) / SCALE, dtype=torch.float32, device=dev)
    used = USED.to(dev)

    def policy(x):
        logits, mu, _, body = pilot.heads(x)
        ls = spread(body).clamp(-2.5, -0.9)
        raw = mu + ls.exp() * torch.randn_like(mu)
        each = -0.5 * ((raw - mu) / ls.exp()) ** 2 - ls - 0.9189
        return logits, mu, raw, each @ used.T  # density of the settings each kind uses

    def critic(net, x, e, raw):
        return net(torch.cat((pilot.normal(x), e, torch.maximum(torch.minimum(raw, hi), lo)), -1))

    anchor = copy.deepcopy(pilot).requires_grad_(False)
    buf = Replay(a.replay, a.envs, dev)
    run = vars(a) | dict(reward_used=reward, algorithm="SAC", tune=fleet.TUNE)
    log, recent, stats = [], [], []
    t0, steps, best, ups = time.time(), 0, -1e9, 0
    nxt = a.check
    while True:
        x = torch.as_tensor(flt.observe(), device=dev)
        e = torch.as_tensor(hidden(flt), device=dev)
        with torch.no_grad():
            logits, _, raw, _ = policy(x)
            kind = torch.distributions.Categorical(logits=logits).sample()
            # Try the other plans now and then, so the critics have seen what they lead to.
            odd = torch.rand(a.envs, device=dev) < (a.odd if steps < a.warm + a.value_first else a.odd / 5)
            kind = torch.where(odd, torch.randint(4, kind.shape, device=dev), kind)
        rew, ended = flt.step(*plans(kind.cpu().numpy(), raw.cpu().numpy(), flt))
        buf.add(
            x.clamp(-60000, 60000), e, kind, raw, torch.as_tensor(rew / UNIT, device=dev, dtype=torch.float32),
            torch.as_tensor(ended, device=dev, dtype=torch.float32),
        )  # fmt: skip
        recent += flt.finish()
        steps += 1
        if steps > a.warm:
            for _ in range(a.updates):
                X, E, K, A, R, G, X2, E2 = buf.sample(a.batch, a.nstep, gamma)
                al = log_al.exp().detach()
                with torch.no_grad():
                    lg, _, raw2, dens = policy(X2)
                    p = torch.softmax(lg, -1)
                    v = (p * (torch.min(*critic(slow, X2, E2, raw2)) - al[0] * torch.log_softmax(lg, -1) - al[1] * dens)).sum(-1)
                    goal = R + G * v
                qa, qb = (c.gather(1, K[:, None]).squeeze(1) for c in critic(q, X, E, A))
                loss_q = ((qa - goal) ** 2).mean() + ((qb - goal) ** 2).mean()
                opt_q.zero_grad(set_to_none=True)
                loss_q.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt_q.step()
                with torch.no_grad():
                    for s, w in zip(slow.parameters(), q.parameters(), strict=True):
                        s.lerp_(w, a.tau)
                ups += 1
                if steps <= a.warm + a.value_first:
                    continue
                lg, mu, raw1, dens = policy(X)
                p, lp = torch.softmax(lg, -1), torch.log_softmax(lg, -1)
                for w in q.parameters():
                    w.requires_grad_(False)
                value = torch.min(*critic(q, X, E, raw1))
                for w in q.parameters():
                    w.requires_grad_(True)
                outside = ((mu - hi).clamp(min=0) ** 2 + (lo - mu).clamp(min=0) ** 2).sum(-1).mean()
                loss_pi = (p * (al[0] * lp + al[1] * dens - value)).sum(-1).mean() + 0.01 * outside
                # Stay near the imitated pilot until the critics have settled.
                hold = a.hold * max(0.0, 1 - (time.time() - t0) / 3600 / (a.hold_until * a.hours))
                if hold:
                    with torch.no_grad():
                        lg0, mu0, _, _ = anchor.heads(X)
                        p0 = torch.softmax(lg0, -1)
                    kl = (p0 * (torch.log_softmax(lg0, -1) - lp)).sum(-1) + 0.5 * ((mu - mu0) ** 2 * (p0 @ used)).sum(-1) / 0.16
                    loss_pi = loss_pi + hold * kl.mean()
                opt_pi.zero_grad(set_to_none=True)
                loss_pi.backward()
                nn.utils.clip_grad_norm_(pilot.actor.parameters(), 1.0)
                opt_pi.step()
                with torch.no_grad():
                    h_kind = -(p * lp).sum(-1).mean()
                    n_used = (p @ used).sum(-1).mean()
                    h_set = -(p * dens).sum(-1).mean() / n_used
                loss_al = log_al[0] * (h_kind - a.h_kind) + log_al[1] * (h_set - a.h_set)
                opt_al.zero_grad()
                loss_al.backward()
                opt_al.step()
                if ups % 10 == 0:
                    stats.append(torch.stack((loss_q.detach(), value.mean().detach() * UNIT, h_kind, h_set)))
        hours = (time.time() - t0) / 3600
        # A clock of training hours decides when to validate and when to stop, as the comparison is equal time.
        if hours >= nxt or hours >= a.hours:
            nxt += a.check
            d = pd.DataFrame(recent)
            recent = []
            s = torch.stack(stats).mean(0).tolist() if stats else [0] * 4
            stats = []
            row = dict(
                decisions=steps * a.envs, hours=hours, rate=steps * a.envs / hours / 3600, q_loss=s[0], q=s[1], h_kind=s[2], h_set=s[3],
                alpha_kind=log_al[0].exp().item(), alpha_set=log_al[1].exp().item(),
                finish=float(100 * (d.outcome == 1).mean()) if len(d) else 0.0,
            )  # fmt: skip
            pilot.eval()
            r = summary(fly(Network(pilot), range(920_000_000, 920_002_048), split="val", **{**make, "les": 0.0}))
            pilot.train()
            row |= {"val_" + k: float(r[k]) for k in ("finish", "reserve", "field", "crash", "kmh", "covered", "ret")}
            score = r.finish + r.reserve - 0.5 * r.crash
            if score > best:
                best = score
                save(pilot, OUT / f"{a.name}-{a.seed}.pt", run | dict(score=float(score), at=steps * a.envs))
            log.append(row)
            (OUT / f"{a.name}-{a.seed}.json").write_text(json.dumps(dict(run=run, imitation_hours=(t0 - began) / 3600, log=log), indent=1))
            print({k: round(v, 4) if abs(v) < 100 else round(v) for k, v in row.items()}, flush=True)
            if hours >= a.hours:
                break
    if a.final:
        pilot, _ = load(OUT / f"{a.name}-{a.seed}.pt", dev)
        s = fly(Network(pilot), range(921_000_000, 921_004_096), split="val", **{**make, "les": 0.0})
        print(by_condition(s).round(1).to_string(), flush=True)
        s.to_csv(OUT / f"{a.name}-{a.seed}-val.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ab-sac")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hours", type=float, default=0.5)
    p.add_argument("--check", type=float, default=0.08)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--replay", type=int, default=384, help="fleet steps kept")
    p.add_argument("--warm", type=int, default=64)
    p.add_argument("--value-first", type=int, default=500)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--nstep", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-q", type=float, default=4e-4)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--alpha", type=float, default=0.002)
    p.add_argument("--h-kind", type=float, default=0.15)
    p.add_argument("--h-set", type=float, default=0.2)
    p.add_argument("--log-std", type=float, default=-1.2)
    p.add_argument("--les", type=float, default=0.15)
    p.add_argument("--imitate", type=int, default=640)
    p.add_argument("--map", default="learned")
    p.set_defaults(scratch=False)
    p.add_argument("--odd", type=float, default=0.05)
    p.add_argument("--hold", type=float, default=0.1)
    p.add_argument("--hold-until", type=float, default=0.5)
    p.add_argument("--final", action="store_true")
    train(p.parse_args())
