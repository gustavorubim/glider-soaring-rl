"""Direct optical PPO and input-masked PPO, with identical optimization budgets."""

import argparse
import time

import numpy as np
import torch
import world_sense as W
from world_les import library
from world_sense_study import MIX
from world_thermal import parent, settings
from world_train import SAFE, hidden
from world_transfer import digest
from world_visual import OUT, SEEDS
from world_visual_sensor import WIDTH, Camera, extend

from soaring_rl.world import fleet
from soaring_rl.world.policy import plans

STEPS, T, N = 32, 64, 1024


def observation(flt, camera):
    obs = flt.observe()
    x = extend(obs, camera.read(flt, obs) if camera is not None else None)
    return torch.as_tensor(x, device="cuda")


def train(arm, seed, volumes):
    t0 = time.monotonic()
    torch.manual_seed(1810 + seed)
    np.random.seed(1810 + seed)
    p = W.widen(W.load(parent(seed))[0].base, WIDTH).train()
    camera = Camera(N) if arm == "direct" else None
    reward = {**fleet.REWARD, **SAFE}
    flt = W.Air(
        N,
        seed=7_000_000_000 + seed * 10_000_000,
        split="train",
        shift=MIX,
        volumes=volumes,
        les=0.15,
        reward=reward,
        **settings(),
    )
    opt = torch.optim.Adam(p.parameters(), lr=4e-5, eps=1e-5)
    # The bootstrap observation is the next rollout's first observation. Expose only once.
    tail = observation(flt, camera)
    for it in range(STEPS):
        opt.param_groups[0]["lr"] = 4e-5 * (1 - it / STEPS)
        rows = []
        with torch.no_grad():
            for _ in range(T):
                x = tail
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
                if camera is not None:
                    camera.reset(d)
                flt.finish()
                tail = observation(flt, camera)
            x, e, k, a, lp, v, r, d = [torch.stack(z) for z in zip(*rows, strict=True)]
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
        # Hold the inherited return scale constant in both continuations.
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
    path = OUT / f"{arm}-{seed}.pt"
    run = dict(
        arm=arm, seed=seed, decisions=STEPS * T * N, reward=reward, parent=digest(parent(seed))
    )
    tmp = path.with_suffix(".tmp")
    W.save(W.Thinker(p), tmp, run)
    tmp.replace(path)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--worker", type=int, default=0)
    args.add_argument("--workers", type=int, default=1)
    a = args.parse_args()
    torch.set_num_threads(1)
    vols = library("train", limit=6)
    jobs = [(arm, seed) for seed in SEEDS for arm in ("direct", "control")]
    for arm, seed in jobs[a.worker :: a.workers]:
        if not (OUT / f"{arm}-{seed}.pt").exists():
            train(arm, seed, vols)
