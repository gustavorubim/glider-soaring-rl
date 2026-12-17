"""Train and score the sensing study's pilots: lift information, other gliders, pace and memory.

Usage: world_sense_study.py --arms control former --seeds 4 1 2    train and score what is missing

Start several copies to share the work. Each arm continues a frozen pilot. The loop is world_train's PPO with room for extra inputs and memory networks.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import world_sense as W
import world_sense_centre as C
from world_frontier_train import parent
from world_les import library
from world_train import EXTRA, SAFE, hidden
from world_transfer import FROZEN, digest

from soaring_rl.world import cockpit, fleet, lift
from soaring_rl.world.policy import load as load_pilot
from soaring_rl.world.policy import plans

OUT = C.OUT
ROOT = fleet.ROOT
SEEDS = (4, 1, 2, 3, 5)
STEPS = 10_485_760
MIX = (0.0, 0.5, 1.0, 0.5)
T, N, BATCH = 64, 2048, 8192
EVERY = 24
NOW, LATER = (0.0, 0.0), (0.0, 600.0)
FILTER = dict(jump=2.0, lag=1.5)  # best mean change over normal and rough air in the sweep (seed 4, 955000000)


def info(radius=None, leads=NOW):
    return dict(parent="upper", steps=STEPS // 2, every=6, radius=radius, leads=leads)


ARMS = {
    "control": {},
    "filter": dict(centring="filter"),
    "learned": dict(centring="learned"),
    "both": dict(centring="both"),
    "mates": dict(mates=3),
    "pace12": dict(speed=12.0),
    "pace20": dict(speed=20.0),
    "pace32": dict(speed=32.0),
    "grouped": dict(grouped=True),
    "window": dict(memory="window"),
    "former": dict(memory="former"),
    "gru": dict(memory="gru"),
    "xl": dict(memory="xl"),
    "info-none": info(),
    "info-2km": info(2000.0),
    "info-5km": info(5000.0),
    "info-10km": info(10000.0),
    "info-now": info(1e9),
    "info-ahead": info(1e9, LATER),
    "info-5min": info(1e9, (-300.0, -300.0)),
    "info-10min": info(1e9, (-600.0, -600.0)),
    "info-20min": info(1e9, (-1200.0, -1200.0)),
}
PANELS = {
    **C.PANELS,
    "les": dict(les=1.0),
    "rough16": dict(tune=dict(rough=1.6)),
    "same-task": dict(same=1.0),
    "other-task": dict(same=0.0),
    "alone": dict(mates=0),
}
MAIN = tuple(C.PANELS)


def start(arm, seed):
    if ARMS[arm].get("parent") == "upper":
        row = json.loads(FROZEN.read_text())["upper"]
        if digest(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Changed reference pilot")
        return ROOT / row["path"]
    return parent(seed)


def world(arm):
    """What the arm flies in, the same for training and scoring."""
    a = ARMS[arm]
    if a.get("radius"):
        est = W.Limited(a["radius"])
    else:
        est = lift.load()
    kw = dict(estimator=est, every=a.get("every", EVERY), leads=a.get("leads", LATER), record=bool(a.get("memory")))
    if a.get("mates"):
        kw |= dict(mates=a["mates"], same=0.5)
    if a.get("centring") == "filter":
        if not FILTER:
            raise ValueError("Choose the filter from experiment 1 first")
        kw["centring"] = FILTER
    elif a.get("centring") in ("learned", "both"):
        kw |= dict(centring=FILTER if a["centring"] == "both" else dict(miss=1.0), centre=C.Mapped(hold=0.5))  # chosen in the sweep, like FILTER
    return kw


def target(arm, seed):
    return OUT / f"pilots/{arm}-{seed}.pt"


def train(arm, seed, volumes):
    a = ARMS[arm]
    steps = a.get("steps", STEPS)
    torch.manual_seed(seed + 100)
    np.random.seed(seed + 100)
    device = "cuda"
    reward = {**fleet.REWARD, **SAFE, "speed": a.get("speed", SAFE["speed"])}
    flt = W.Air(N, seed=1_000_000_000 + 50_000_000 * (70 + seed), reward=reward, shift=MIX, volumes=volumes, les=0.15, **world(arm))
    base = W.widen(load_pilot(start(arm, seed), device)[0], W.MATE * a.get("mates", 0))
    pilot = W.Thinker(base, a.get("memory", "")).to(device).train()
    mem = pilot.memory
    carried = mem is not None and mem.carried
    grouped = carried or a.get("grouped", False)
    new = [p for k, p in pilot.named_parameters() if not k.startswith("base.")]
    lr = 8e-5
    opt = torch.optim.Adam([dict(params=base.parameters(), lr=lr, scale=1.0)] + ([dict(params=new, lr=4 * lr, scale=4.0)] if new else []), eps=1e-5)
    width = cockpit.WIDTH + W.MATE * a.get("mates", 0)

    def empty(*shape, **kw):
        return torch.zeros(T, N, *shape, device=device, **kw)

    buf = dict(x=empty(width), e=empty(EXTRA), k=empty(dtype=torch.long), a=empty(5), lp=empty(), v=empty(), r=empty(), d=empty())
    tok = empty(W.TOKEN) if mem else None
    K = W.KEEP
    if mem:
        ctx = mem.start(N, device)
        if not carried:
            # Records of the previous stretch, and which flight each belongs to.
            old, old_id = torch.zeros(K - 1, N, W.TOKEN, device=device), -torch.ones(K - 1, N, dtype=torch.long, device=device)
            now_id, ids = torch.zeros(N, dtype=torch.long, device=device), torch.zeros(T, N, dtype=torch.long, device=device)
    gamma, lam, epochs, clip, entropy = reward["gamma"], 0.98, 4, 0.2, 0.002
    done, it, t0, log, recent = 0, 0, time.time(), [], []
    while done < steps:
        frac = done / steps
        for q in opt.param_groups:
            q["lr"] = lr * q["scale"] * max(0.05, 1 - frac)
        first = tuple(c.clone() for c in ctx) if carried else None
        for t in range(T):
            obs = flt.observe()
            x, e = torch.as_tensor(obs, device=device), torch.as_tensor(hidden(flt), device=device)
            with torch.no_grad():
                m = None
                if mem:
                    tok[t] = torch.as_tensor(flt.tokens(obs), device=device)
                    if not carried:
                        ids[t] = now_id
                    m, ctx = mem.step(tok[t], ctx)
                lo, mu = pilot.heads(x, m)
                kind = torch.distributions.Categorical(logits=lo).sample()
                raw = mu + base.log_std.exp() * torch.randn_like(mu)
                lp, v = base.log_prob(lo, mu, kind, raw), base.value(x, e)
            buf["x"][t], buf["e"][t], buf["k"][t], buf["a"][t], buf["lp"][t], buf["v"][t] = x, e, kind, raw, lp, v
            rew, ended = flt.step(*plans(kind.cpu().numpy(), raw.cpu().numpy(), flt))
            gone = torch.as_tensor(ended.copy(), device=device)
            buf["r"][t], buf["d"][t] = torch.as_tensor(rew, device=device, dtype=torch.float32), gone.float()
            if mem:
                ctx = mem.reset(ctx, gone)
                if not carried:
                    now_id += gone
            recent += flt.finish()
        done += T * N
        with torch.no_grad():
            obs = flt.observe()
            last = base.value(torch.as_tensor(obs, device=device), torch.as_tensor(hidden(flt), device=device))
            scale = base.ret_std.clone()
            vals = torch.cat((buf["v"], last[None])) * scale
            adv, run_adv = torch.zeros(T, N, device=device), torch.zeros(N, device=device)
            for t in reversed(range(T)):
                live = 1 - buf["d"][t]
                run_adv = buf["r"][t] + gamma * live * vals[t + 1] - vals[t] + gamma * lam * live * run_adv
                adv[t] = run_adv
            ret = adv + vals[:T]
            base.ret_std.lerp_(ret.std().clamp(min=0.1), 0.5 if it == 0 else 0.02)
            for w in (base.critic[-1].weight, base.critic[-1].bias):
                w.mul_(scale / base.ret_std)
            ret, old_v = ret / base.ret_std, vals[:T] / base.ret_std
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            if mem and not carried:
                tape, tape_id = torch.cat((old, tok)), torch.cat((old_id, ids))
        stats = []
        for _ in range(epochs):
            if grouped:
                groups = torch.randperm(N, device=device).split(BATCH // T)
            else:
                groups = torch.randperm(T * N, device=device).split(BATCH)
            for g in groups:
                if grouped:
                    def pick(b):
                        return b[:, g]
                else:
                    def pick(b):
                        return b.flatten(0, 1)[g]
                m = None
                if carried:
                    m = mem.sequence(tok[:, g], tuple(c[g] for c in first), buf["d"][:, g] > 0.5)
                elif mem:
                    r, c = g // N, g % N
                    at = r[:, None] + torch.arange(K, device=device)
                    m = mem.embed(tape[at, c[:, None]], tape_id[at, c[:, None]] == ids[r, c][:, None])
                X = pick(buf["x"])
                lo, mu = pilot.heads(X, m)
                lp = base.log_prob(lo, mu, pick(buf["k"]), pick(buf["a"]))
                ratio = (lp - pick(buf["lp"])).exp()
                A = pick(adv)
                pi = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                v, R, V0 = base.value(X, pick(buf["e"])), pick(ret), pick(old_v)
                vf = 0.5 * torch.max((v - R) ** 2, (V0 + (v - V0).clamp(-0.3, 0.3) - R) ** 2).mean()
                ent = base.entropy(lo).mean()
                loss = pi - entropy * (1 - 0.8 * frac) * ent + vf
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pilot.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    stats.append(torch.stack((vf, ent, ((ratio - 1) - (lp - pick(buf["lp"]))).mean())))
            kl = torch.stack(stats[-len(groups) :])[:, 2].mean().item()
            if kl > 0.03:
                break
        if mem and not carried:
            old, old_id = tape[-(K - 1) :].clone(), tape_id[-(K - 1) :].clone()
        it += 1
        if it % 8 == 0 or done >= steps:
            d = pd.DataFrame(recent)
            recent = []
            log.append(dict(decisions=done, rate=done / (time.time() - t0), kl=kl, value=torch.stack(stats)[:, 0].mean().item(),
                            entropy=torch.stack(stats)[:, 1].mean().item(), flights=len(d), finish=float(100 * (d.outcome == 1).mean())))  # fmt: skip
            print(arm, seed, {k: round(v, 3) for k, v in log[-1].items()}, flush=True)
    path = target(arm, seed)
    run = dict(arm=arm, seed=seed, settings={k: v for k, v in a.items()}, at=done, start=digest(start(arm, seed)), reward=reward, filter=FILTER)
    if a.get("centring") in ("learned", "both"):
        run["centre"] = digest(OUT / "map.pt")
    W.save(pilot, path, run)
    path.with_suffix(".json").write_text(json.dumps(dict(run=run, log=log), indent=1))


def folder(first):
    return OUT / f"flights-{first // 1_000_000}"


def score(arm, seed, panel, first, volumes):
    path = folder(first) / f"{panel}--{arm}-{seed}.csv"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if arm == "wide":
        pilot, kw = W.Thinker(load_pilot(parent(seed), "cuda")[0]), world("control")
    else:
        pilot, run = W.load(target(arm, seed))
        if ARMS[arm].get("centring") in ("filter", "both") and run["filter"] != FILTER:
            raise ValueError("The filter changed after training")
        if "centre" in run and run["centre"] != digest(OUT / "map.pt"):
            raise ValueError("The learned centre changed after training")
        kw = world(arm)
    kw |= PANELS[panel]
    if panel == "alone":
        # Reports never arrive, so the inputs stay at zero.
        kw |= dict(mates=ARMS[arm].get("mates", 0), alone=bool(ARMS[arm].get("mates")))
    if panel == "les":
        kw["volumes"] = volumes
    t = time.time()
    d = W.fly(W.Flyer(pilot), range(first, first + C.COUNT), split="val", **kw)
    d.to_csv(path, index=False)
    print(panel, arm, seed, f"finish {100 * (d.outcome == 1).mean():.2f} {time.time() - t:.0f}s", flush=True)


def claim(path):
    """True for the one worker that gets to make this file. Locks left by a killed worker must be deleted by hand."""
    lock = path.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return None
    try:
        lock.open("x").close()
    except FileExistsError:
        return None
    return lock


def work(arms, seeds, panels, first):
    """Train and score whatever is missing. Start as many of these side by side as the processor allows."""
    volumes, recorded = None, library("val") if "les" in panels else None
    for s in seeds:
        for arm in arms:
            lock = claim(target(arm, s)) if arm != "wide" else None
            if lock:
                volumes = volumes or library("train")
                try:
                    train(arm, s, volumes)
                finally:
                    lock.unlink()
            if arm != "wide" and not target(arm, s).exists():
                continue  # another worker is training it and will score it
            for q in panels:
                lock = claim(folder(first) / f"{q}--{arm}-{s}.csv")
                if lock:
                    try:
                        score(arm, s, q, first, recorded)
                    finally:
                        lock.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS[:3])
    p.add_argument("--panels", nargs="+", default=MAIN)
    p.add_argument("--first", type=int, default=956_000_000)
    a = p.parse_args()
    torch.set_num_threads(1)
    work(a.arms, a.seeds, a.panels, a.first)
