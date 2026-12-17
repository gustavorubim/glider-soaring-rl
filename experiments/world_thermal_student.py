"""Paired PPO continuations, with/without six fixed student predictions from training forks."""

import time

import numpy as np
import torch
import world_sense as W
from world_les import library
from world_sense_study import MIX
from world_thermal import OUT, SEEDS, parent, settings
from world_thermal_forks import infer, load
from world_train import SAFE, hidden

from soaring_rl.world import fleet
from soaring_rl.world.policy import plans

STEPS, T, N = 16, 64, 1024


def expand(obs, est):
    if est is None:
        return torch.nn.functional.pad(obs, (0, 6))
    pred = infer(est, obs).clamp(-3, 3)
    pred[:, 5] *= (obs[:, 26] + obs[:, 27]) * (obs[:, 29] >= 0.2)
    return torch.cat((obs, pred), 1)


class Student(W.Flyer):
    def __init__(self, p, est):
        super().__init__(p)
        self.est = est

    @torch.no_grad()
    def __call__(self, obs, flt):
        x = expand(torch.as_tensor(obs, device=self.device), self.est)
        lo, mu = self.pilot.heads(x)
        return plans(lo.argmax(1).cpu().numpy(), mu.cpu().numpy(), flt)


def trained(arm, seed):
    net = W.load(OUT / f"{arm}-{seed}.pt")[0]
    return Student(net, load("predict", seed) if arm == "student" else None)


def train(arm, seed, volumes):
    t0 = time.monotonic()
    # Both arms have exactly the same architecture, rollouts and optimization settings.
    est = load("predict", seed) if arm == "student" else None
    p = W.widen(W.load(parent(seed))[0].base, 6).train()
    reward = {**fleet.REWARD, **SAFE}
    flt = W.Air(
        N,
        seed=6_000_000_000 + seed * 10_000_000,
        split="train",
        shift=MIX,
        volumes=volumes,
        les=0.15,
        reward=reward,
        **settings(),
    )
    opt = torch.optim.Adam(p.parameters(), lr=4e-5, eps=1e-5)
    torch.manual_seed(810 + seed)
    np.random.seed(810 + seed)
    for it in range(STEPS):
        opt.param_groups[0]["lr"] = 4e-5 * (1 - it / STEPS)
        rows = []
        with torch.no_grad():
            for _ in range(T):
                obs = torch.as_tensor(flt.observe().copy(), device="cuda")
                x = expand(obs, est)
                e = torch.as_tensor(hidden(flt), device="cuda")
                k, a, lp, _ = p.act(x)
                v = p.value(x, e)
                r, d = flt.step(*plans(k.cpu().numpy(), a.cpu().numpy(), flt))
                rows.append(
                    (
                        x,
                        e,
                        k,
                        a,
                        lp,
                        v,
                        torch.as_tensor(r, dtype=torch.float32, device="cuda"),
                        torch.as_tensor(d, device="cuda"),
                    )
                )
                flt.finish()
            x, e, k, a, lp, v, r, d = [torch.stack(z) for z in zip(*rows, strict=True)]
            obs = torch.as_tensor(flt.observe(), device="cuda")
            tail = expand(obs, est)
            last = p.value(tail, torch.as_tensor(hidden(flt), device="cuda"))
            vals = torch.cat([v, last[None]]) * p.ret_std
            gae = torch.zeros_like(last)
            adv = torch.zeros_like(v)
            for t in reversed(range(T)):
                disc = reward["gamma"] * (~d[t])
                gae = r[t] + disc * (vals[t + 1] + 0.98 * gae) - vals[t]
                adv[t] = gae
            target = (adv + vals[:-1]) / p.ret_std
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # Hold the inherited return scale constant in both small continuations.
        for _ in range(4):
            divergences = []
            for j in torch.randperm(N * T, device="cuda").split(4096):
                xx, ee, kk, aa, old, before, z, goal = [
                    v_.flatten(0, 1)[j] for v_ in (x, e, k, a, lp, v, adv, target)
                ]
                logits, mu, _, _ = p.heads(xx)
                change = p.log_prob(logits, mu, kk, aa) - old
                ratio = change.exp()
                value = p.value(xx, ee)
                clipped = before + (value - before).clamp(-0.3, 0.3)
                critic = torch.maximum((value - goal).square(), (clipped - goal).square()).mean()
                loss = (
                    -torch.minimum(ratio * z, ratio.clamp(0.8, 1.2) * z).mean()
                    + 0.5 * critic
                    - 0.002 * p.entropy(logits).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(p.parameters(), 0.5, error_if_nonfinite=True)
                opt.step()
                divergences.append(((ratio - 1) - change).detach().mean())
            kl = torch.stack(divergences).mean().item()
            if kl > 0.03:
                break
        if (it + 1) % 4 == 0:
            print(arm, seed, (it + 1) * T * N, round(kl, 5), round(time.monotonic() - t0))
    W.save(
        W.Thinker(p),
        OUT / f"{arm}-{seed}.pt",
        dict(arm=arm, seed=seed, decisions=STEPS * T * N, reward=reward),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    vols = library("train", limit=6)
    for seed in SEEDS:
        for arm in ("extra", "student"):
            if not (OUT / f"{arm}-{seed}.pt").exists():
                train(arm, seed, vols)
