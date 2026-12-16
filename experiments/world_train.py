"""Train pilots in the batched world (roadmap step 6): imitation warm start, then PPO.

Example: world_train.py --name base --seed 1 --decisions 100e6
The pilot network sees cockpit/2 only. The critic also sees the true weather, and is discarded.
"""

import argparse
import json
import time

import numpy as np
import torch
from world_tools import Network, by_condition, fly, summary

from soaring_rl.world import cockpit, fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic
from soaring_rl.world.policy import USED, Pilot, encode, load, plans, save

OUT = fleet.ROOT / "experiments/results/world/pilots"
EXTRA = 14
SAFE = dict(finish=20.0, reserve=6.0, speed=6.0, field=6.0, crash=16.0, low=0.003)


def hidden(flt):
    """True weather and flight state for the critic."""
    s, p, k = flt.st, flt.pr, flt.sky
    o = np.zeros((flt.n, EXTRA), np.float32)
    S, Q = f.S, f.Q
    o[:, 0], o[:, 1], o[:, 2] = s[:, S["wst"]] / 3, s[:, S["top"]] / 2000, s[:, S["w_air"]] / 3
    o[:, 3], o[:, 4] = 5 * (p[:, Q["wmul"]] - 1), 5 * (p[:, Q["zmul"]] - 1)
    o[:, 5], o[:, 6] = (s[:, S["u1"]] - s[:, S["we"]]) / 3, (s[:, S["v1"]] - s[:, S["wn"]]) / 3
    o[:, 7], o[:, 8] = 10 * (p[:, Q["drag"]] - 1), 10 * (p[:, Q["mass"]] / p[:, Q["d_mass"]] - 1)
    o[:, 9], o[:, 10] = k[:, 17], k[:, 1] / 1000
    o[:, 11] = (s[:, S["low"]] - 300) / 500
    o[:, 12], o[:, 13] = k[:, 6], s[:, S["cbase"]] > 0
    return np.clip(o, -5, 5)


def mask_for(drop):
    m = torch.ones(cockpit.WIDTH)
    for g in filter(None, drop.split(",")):
        m[cockpit.SLICES[g]] = 0.0
    return m


def imitate(pilot, flt, a, device):
    """Copy the conventional pilot first, flying with a growing share of the network's own plans."""
    opt = torch.optim.Adam(pilot.parameters(), 1e-3)
    xs, ks, cs = [], [], []
    state = torch.zeros(flt.n, pilot.memory, device=device) if pilot.memory else None
    seen = 0
    for it in range(a.imitate):
        obs = flt.observe()
        kind, act = classic(obs, use_map=a.map != "none")
        x = torch.as_tensor(obs, device=device)
        if it < 200:
            # Running input statistics, fixed afterwards.
            n = len(x)
            d = x.mean(0) - pilot.mean
            var = pilot.std**2
            tot = seen + n
            var = (var * seen + x.var(0) * n + d**2 * seen * n / tot) / tot
            pilot.mean += d * n / tot
            pilot.std.copy_(var.sqrt().clamp(min=0.05))
            seen = tot
        xs.append(x)
        ks.append(torch.as_tensor(kind, device=device))
        cs.append(torch.as_tensor(encode(act, flt), device=device))
        with torch.no_grad():
            nk, raw, _, state = pilot.act(x, state)
        mine = np.random.random(flt.n) < min(0.7, it / a.imitate)
        pk, pa = plans(nk.cpu().numpy(), raw.cpu().numpy(), flt)
        _, ended = flt.step(np.where(mine, pk, kind), np.where(mine[:, None], pa, act))
        if state is not None:
            state[torch.as_tensor(ended, device=device)] = 0
        flt.finish()
        if a.scratch:
            xs, ks, cs, loss = [], [], [], torch.zeros(())
            continue
        if len(xs) == 32:
            X, K, C = torch.stack(xs), torch.stack(ks), torch.stack(cs)
            if pilot.memory:
                for _ in range(4):
                    i = torch.randperm(flt.n, device=device)[: flt.n // 2]
                    h, out = torch.zeros(len(i), pilot.memory, device=device), []
                    for t in range(32):
                        lo, mu, h, _ = pilot.heads(X[t, i], h)
                        out.append(torch.cat((lo, mu), -1))
                    o = torch.stack(out)
                    loss = copy_loss(o[..., :4], o[..., 4:], K[:, i], C[:, i])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            else:
                X, K, C = X.flatten(0, 1), K.flatten(), C.flatten(0, 1)
                for i in torch.randperm(len(X), device=device).split(16384):
                    lo, mu, _, _ = pilot.heads(X[i])
                    loss = copy_loss(lo, mu, K[i], C[i])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            xs, ks, cs = [], [], []
    print("imitation loss", round(loss.item(), 4), flush=True)


def copy_loss(logits, mu, kind, target):
    used = USED.to(mu.device)[kind]
    return torch.nn.functional.cross_entropy(logits.flatten(0, -2), kind.flatten()) + (((mu - target) ** 2) * used).sum(-1).mean()


def train(a, *, volumes=None, estimator_factory=None, reward_adjustment=None):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(1)
    device = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    reward = {**fleet.REWARD, **json.loads(a.reward)}
    reward["gamma"] = a.gamma ** (a.seconds / 10)
    if a.les > 0 and volumes is None:
        from world_les import library

        volumes = library("train")
    factories = {"learned": lambda: lift.load(), "true": lift.Perfect, "none": lambda: None}
    est = (estimator_factory or factories[a.map])()
    make = dict(reward=reward, estimator=est, volumes=volumes, les=a.les, seconds=a.seconds, every=max(1, round(a.every * 10 / a.seconds)))
    flt = fleet.Fleet(a.envs, seed=1_000_000_000 + 50_000_000 * a.seed, shift=a.mix or a.shift,
                      keep_truth=bool(a.teacher), **make)
    if a.start:
        pilot, _ = load(a.start, device)
        pilot.train()
        if a.drop:
            pilot.mask.mul_(mask_for(a.drop).to(device))
    else:
        pilot = Pilot(hidden=tuple(map(int, a.hidden.split(","))), extra=0 if a.plain_critic else EXTRA, memory=a.memory, aux=EXTRA if a.aux else 0).to(device)
        pilot.mask.copy_(mask_for(a.drop))
        imitate(pilot, flt, a, device)
        with torch.no_grad():
            pilot.log_std.fill_(a.log_std)
    guide = load(a.teacher, device)[0] if a.teacher else None
    if guide:
        if guide.memory:
            raise ValueError("Guidance currently requires a feed-forward teacher")
        shown = np.zeros_like(flt.obs)
    run = {k: v for k, v in vars(a).items()} | dict(reward_used=reward, inputs="cockpit/2", tune=fleet.TUNE)
    T, N = a.horizon, a.envs
    opt = torch.optim.Adam(pilot.parameters(), a.lr, eps=1e-5)
    gamma, lam = reward["gamma"], a.lam
    total = int(a.decisions)
    buf = dict(
        x=torch.zeros(T, N, cockpit.WIDTH, device=device), e=torch.zeros(T, N, EXTRA, device=device),
        k=torch.zeros(T, N, dtype=torch.long, device=device), a=torch.zeros(T, N, 5, device=device),
        lp=torch.zeros(T, N, device=device), v=torch.zeros(T + 1, N, device=device),
        r=torch.zeros(T, N, device=device), d=torch.zeros(T, N, device=device),
    )  # fmt: skip
    if guide:
        buf["gl"], buf["gm"] = torch.zeros(T, N, 4, device=device), torch.zeros(T, N, 5, device=device)
    state = torch.zeros(N, pilot.memory, device=device) if pilot.memory else None
    done, t0, log, recent = 0, time.time(), [], []
    best, it = -1e9, 0
    while done < total:
        frac = done / total
        for q in opt.param_groups:
            q["lr"] = a.lr * max(0.05, 1 - frac)
        start_state = state.clone() if state is not None else None
        for t in range(T):
            obs = flt.observe()
            x, e = torch.as_tensor(obs, device=device), torch.as_tensor(hidden(flt), device=device)
            with torch.no_grad():
                kind, raw, lp, state = pilot.act(x, state)
                v = pilot.value(x, e)
                if guide:
                    cockpit.observe(flt.st, flt.pr, flt.climbs, flt.wx, flt.wy, flt.book.W, lift.scaled(flt.truth), flt.lift_at, flt.book.season, shown)
                    buf["gl"][t], buf["gm"][t], _, _ = guide.heads(torch.as_tensor(shown, device=device))
            buf["x"][t], buf["e"][t], buf["k"][t], buf["a"][t], buf["lp"][t], buf["v"][t] = x, e, kind, raw, lp, v
            action = kind.cpu().numpy()
            adjustment = reward_adjustment(obs, action) if reward_adjustment else None
            rew, ended = flt.step(*plans(action, raw.cpu().numpy(), flt))
            if adjustment is not None:
                rew += adjustment
            buf["r"][t] = torch.as_tensor(rew, device=device, dtype=torch.float32)
            buf["d"][t] = torch.as_tensor(ended, device=device, dtype=torch.float32)
            if state is not None:
                state = state * (1 - buf["d"][t])[:, None]
            recent += flt.finish()
        done += T * N
        with torch.no_grad():
            x, e = torch.as_tensor(flt.observe(), device=device), torch.as_tensor(hidden(flt), device=device)
            scale = pilot.ret_std.clone()
            vals = torch.cat((buf["v"][:T], pilot.value(x, e)[None])) * scale
            adv, run_adv = torch.zeros(T, N, device=device), torch.zeros(N, device=device)
            for t in reversed(range(T)):
                live = 1 - buf["d"][t]
                delta = buf["r"][t] + gamma * live * vals[t + 1] - vals[t]
                run_adv = delta + gamma * lam * live * run_adv
                adv[t] = run_adv
            ret = adv + vals[:T]
            new = ret.std().clamp(min=0.1)
            pilot.ret_std.lerp_(new, 0.5 if it == 0 else 0.02)
            # Keep the critic's outputs unchanged when the scale moves.
            for w in (pilot.critic[-1].weight, pilot.critic[-1].bias):
                w.mul_(scale / pilot.ret_std)
            ret, old_v = ret / pilot.ret_std, vals[:T] / pilot.ret_std
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        kl_sum = 0.0
        guide_w = a.guide * max(0.0, 1 - frac / a.guide_until) if guide else 0.0
        stats = []
        only_value = a.start == "" and done < a.value_first * N * T
        for _ in range(a.epochs):
            if pilot.memory:
                groups = torch.randperm(N, device=device).split(max(1, a.batch // T))
            else:
                groups = torch.randperm(T * N, device=device).split(a.batch)
            for g in groups:
                if pilot.memory:
                    def pick(b):
                        return b[:, g]
                    h, o = start_state[g], []
                    X = buf["x"][:, g]
                    for t in range(T):
                        lo, mu, h, body = pilot.heads(X[t], h)
                        h = h * (1 - buf["d"][t, g])[:, None]
                        o.append((lo, mu, body))
                    lo, mu, body = (torch.stack(q) for q in zip(*o, strict=True))
                else:
                    def pick(b):
                        return b.flatten(0, 1)[g]
                    X = pick(buf["x"])
                    lo, mu, _, body = pilot.heads(X)
                E = pick(buf["e"])
                lp = pilot.log_prob(lo, mu, pick(buf["k"]), pick(buf["a"]))
                ratio = (lp - pick(buf["lp"])).exp()
                A = pick(adv)
                pi = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                v, R, V0 = pilot.value(X, E), pick(ret), pick(old_v)
                vf = 0.5 * torch.max((v - R) ** 2, (V0 + (v - V0).clamp(-0.3, 0.3) - R) ** 2).mean()
                ent = pilot.entropy(lo).mean()
                loss = (0.0 if only_value else 1.0) * (pi - a.entropy * (1 - 0.8 * frac) * ent) + vf
                if guide_w:
                    gl, gm = pick(buf["gl"]), pick(buf["gm"])
                    p = torch.softmax(gl, -1)
                    use = (p[..., None] * USED.to(device)).sum(-2)
                    loss = loss + guide_w * ((p * (torch.log_softmax(gl, -1) - torch.log_softmax(lo, -1))).sum(-1) + 0.5 * ((gm - mu) ** 2 * use).sum(-1)).mean()
                if pilot.aux is not None:
                    loss = loss + 0.1 * ((pilot.aux(body) - E) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pilot.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (lp - pick(buf["lp"]))).mean()
                stats.append(torch.stack((pi.detach(), vf.detach(), ent.detach(), kl)))
            kl_sum = torch.stack(stats[-len(groups) :])[:, 3].mean().item()
            if kl_sum > a.max_kl:
                break
        it += 1
        if it % a.report == 0 or done >= total:
            import pandas as pd

            d = pd.DataFrame(recent[-20000:])
            q = torch.stack(stats).mean(0).tolist()
            row = dict(decisions=done, hours=(time.time() - t0) / 3600, rate=done / (time.time() - t0), kl=kl_sum, value=q[1], entropy=q[2],
                       std=pilot.log_std.exp().mean().item(), flights=len(d), finish=float(100 * (d.outcome == 1).mean()) if len(d) else 0,
                       crash=float(100 * (d.outcome == 3).mean()) if len(d) else 0)  # fmt: skip
            recent = []
            if not a.fixed_budget and (it % (a.report * a.check) == 0 or done >= total):
                pilot.eval()
                s = fly(Network(pilot), range(920_000_000, 920_000_000 + a.val), split="val", **{**make, "les": 0.0})
                pilot.train()
                r = summary(s)
                row |= {"val_" + k: float(r[k]) for k in ("finish", "reserve", "field", "crash", "kmh", "covered", "ret")}
                v = r.finish + r.reserve - 0.5 * r.crash
                if v > best:
                    best = v
                    save(pilot, OUT / f"{a.name}-{a.seed}.pt", run | dict(score=v, at=done))
            log.append(row)
            (OUT / f"{a.name}-{a.seed}.json").write_text(json.dumps(dict(run=run, log=log), indent=1))
            print({k: round(v, 3) if v < 100 else round(v) for k, v in row.items()}, flush=True)
    save(pilot, OUT / f"{a.name}-{a.seed}-last.pt", run | dict(at=done))
    if a.fixed_budget:
        return
    pilot, _ = load(OUT / f"{a.name}-{a.seed}.pt", device)
    s = fly(Network(pilot), range(921_000_000, 921_004_096), split="val", **{**make, "les": 0.0})
    print(by_condition(s).round(1).to_string(), flush=True)
    s.to_csv(OUT / f"{a.name}-{a.seed}-val.csv", index=False)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--decisions", type=float, default=60e6)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--every", type=int, default=24)
    p.add_argument("--map", choices=("learned", "true", "none"), default="learned")
    p.add_argument("--drop", default="", help="input groups to blank")
    p.add_argument("--les", type=float, default=0.0)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--mix", type=lambda s: tuple(map(float, s.split(","))),
                   help="Cycle through these simulator shifts on successive training seeds")
    p.add_argument("--fixed-budget", action="store_true",
                   help="Save the last update without selecting or scoring on validation")
    p.add_argument("--hidden", default="384,256,192")
    p.add_argument("--memory", type=int, default=0)
    p.add_argument("--aux", action="store_true")
    p.add_argument("--plain-critic", action="store_true")
    p.add_argument("--teacher", default="")
    p.add_argument("--guide", type=float, default=0.3)
    p.add_argument("--guide-until", type=float, default=0.4)
    p.add_argument("--start", default="")
    p.add_argument("--scratch", action="store_true", help="collect input statistics but copy nobody")
    p.add_argument("--imitate", type=int, default=640)
    p.add_argument("--value-first", type=int, default=4)
    p.add_argument("--reward", default=json.dumps(SAFE))
    p.add_argument("--gamma", type=float, default=0.9995)
    p.add_argument("--lam", type=float, default=0.98)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--log-std", type=float, default=-0.9)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.004)
    p.add_argument("--max-kl", type=float, default=0.03)
    p.add_argument("--report", type=int, default=10)
    p.add_argument("--check", type=int, default=4)
    p.add_argument("--val", type=int, default=2048)
    return p


if __name__ == "__main__":
    train(options().parse_args())
