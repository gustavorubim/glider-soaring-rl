"""Route PPO with counterfactual lift and ranking labels. Never imported at inference."""

import argparse
import json
import time

import numpy as np
import torch
import world_sense as W
import world_thermal as T
import world_visual_predict as P
from torch.nn import functional as F
from world_routes import OUT, SEEDS, predictor
from world_routes_camera import Optics
from world_routes_policy import Ranker, apply_track, inputs
from world_sense_study import MIX
from world_train import SAFE, hidden
from world_visual_fit import labels

from soaring_rl.world import fleet

STEPS, LENGTH, N = 32, 64, 1024
REWARD = {**fleet.REWARD, **SAFE}


def stream(seed, n, start):
    return W.Air(
        n,
        seed=start + 10_000_000 * seed,
        split="train",
        shift=MIX,
        reward=dict(REWARD),
        **T.settings(),
    )


def targets(flt, ids, x):
    y = labels(
        ids, flt.st, flt.pr, flt.sky, flt.book.W, flt.vol, flt.meta, flt.course(), x.cpu().numpy()
    )
    return torch.as_tensor(y, device=x.device)


def utility(y):
    energy = y + 1.5 * (y > 1).float()
    return energy.mean(2) + 0.45 * energy.amax(2)


def auxiliary(model, context, pred, logits, y):
    # The soft label compares all tracks at the same position and time.
    forecast = F.mse_loss(pred[..., 0], y) + F.binary_cross_entropy_with_logits(
        pred[..., 1], (y > 1).float()
    )
    best = F.softmax((utility(y) - model.cost(context)) / 0.65, dim=1)
    ranking = -(best * F.log_softmax(logits, dim=1)).sum(1).mean()
    return forecast, ranking


def gae(reward, done, values):
    """The fixed Core critic is a baseline at all ticks, including those without camera actions."""
    out = torch.zeros_like(reward)
    future = torch.zeros_like(values[0])
    for t in reversed(range(len(reward))):
        disc = REWARD["gamma"] * (~done[t])
        future = reward[t] - values[t] + disc * (values[t + 1] + 0.98 * future)
        out[t] = future
    return out


@torch.no_grad()
def rollout(flt, camera, core, model):
    records, values, rewards, dones, where = [], [], [], [], []
    for t in range(LENGTH):
        obs = flt.observe()
        kind, act = core(obs, flt)
        values.append(value(flt, obs, core))
        clouds = camera.read(flt, obs)
        ids = P.eligible(kind, act, obs, clouds)
        if len(ids):
            x, c = inputs(ids, obs, flt.st, clouds, act, "cuda")
            logits, _ = model(x, c)
            dist = torch.distributions.Categorical(logits=logits)
            chosen = dist.sample()
            y = targets(flt, ids, x)
            records.append((x, c, y, chosen, dist.log_prob(chosen)))
            where.append(ids + t * N)
            apply_track(ids, act, chosen.cpu().numpy())
        r, done = flt.step(kind, act)
        rewards.append(r.copy())
        dones.append(done.copy())
        camera.reset(done)
        flt.finish()
    values.append(value(flt, flt.observe(), core))
    adv = gae(
        torch.as_tensor(np.stack(rewards), device="cuda", dtype=torch.float32),
        torch.as_tensor(np.stack(dones), device="cuda"),
        torch.stack(values),
    )
    a = adv.flatten()[torch.as_tensor(np.concatenate(where), device="cuda")]
    return [torch.cat(v) for v in zip(*records, strict=True)] + [(a - a.mean()) / (a.std() + 1e-8)]


def value(flt, obs, core):
    base = core.pilot.base
    return (
        base.value(torch.as_tensor(obs, device="cuda"), torch.as_tensor(hidden(flt), device="cuda"))
        * base.ret_std
    )


def update(model, optimizer, batch):
    for _ in range(4):
        stats = []
        for idx in torch.randperm(len(batch[0]), device="cuda").split(1024):
            x, c, y, chosen, old, a = [z[idx] for z in batch]
            logits, pred = model(x, c)
            dist = torch.distributions.Categorical(logits=logits)
            change = dist.log_prob(chosen) - old
            ratio = change.exp()
            policy = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
            forecast, rank = auxiliary(model, c, pred, logits, y)
            loss = policy - 0.002 * dist.entropy().mean() + 0.10 * forecast + 0.045 * rank
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            stats.append(torch.stack((((ratio - 1) - change).mean(), forecast, rank)).detach())
        kl, error, order = torch.stack(stats).mean(0).tolist()
        if kl > 0.03:
            break
    return dict(kl=kl, prediction_loss=error, ranking_loss=order, active=len(batch[0]))


@torch.no_grad()
def audit(seed, core, model, initial):
    """Compare both models on identical new Core trajectories within training weather."""
    flt = stream(seed, 384, 10_000_000_000)
    cam = Optics(flt.n, "train")
    rows = []
    for t in range(192):
        obs = flt.observe()
        kind, act = core(obs, flt)
        clouds = cam.read(flt, obs)
        if t % 3 == 1:
            ids = P.eligible(kind, act, obs, clouds)
            if len(ids):
                x, c = inputs(ids, obs, flt.st, clouds, act, "cuda")
                y = targets(flt, ids, x)
                fields = [torch.as_tensor(cam.mode[ids], device="cuda")]
                for policy in (initial, model):
                    logits, pred = policy(x, c)
                    best = logits.argmax(1, keepdim=True)
                    fields.extend(
                        (
                            (pred[..., 0] - y).square().mean((1, 2)),
                            (pred[..., 1].sigmoid() - (y > 1).float()).square().mean((1, 2)),
                            y.mean(2).gather(1, best).flatten(),
                        )
                    )
                rows.append(torch.stack(fields, 1))
        _, done = flt.step(kind, act)
        cam.reset(done)
        flt.finish()
    data = torch.cat(rows).cpu().numpy()
    from world_routes_camera import MODES

    out = {}
    for name, code in MODES.items():
        r = data[data[:, 0] == code]
        if not len(r):
            raise ValueError(name)
        z = r[:, 1:].mean(0)
        out[name] = dict(count=len(r))
        for key, start in (("predict", 0), ("rank", 3)):
            mse, brier, picked = z[start : start + 3]
            out[name][key] = dict(
                rmse=float(np.sqrt(mse)), brier=float(brier), picked=float(picked)
            )
    return out


def train(seed):
    t0 = time.monotonic()
    torch.manual_seed(2310 + seed)
    np.random.seed(2310 + seed)
    predictor(seed)
    flt = stream(seed, N, 9_000_000_000)
    camera = Optics(N, "train")
    core = W.Flyer(W.load(T.parent(seed))[0])
    model = Ranker().cuda()
    model.point.load_state_dict(P.load(seed).state_dict())
    initial = Ranker().cuda().eval()
    initial.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00025, eps=1e-5)
    log = []
    for it in range(STEPS):
        optimizer.param_groups[0]["lr"] = 0.00025 * (1 - it / STEPS)
        log.append(update(model, optimizer, rollout(flt, camera, core, model)))
        if (it + 1) % 4 == 0:
            print(
                seed,
                it + 1,
                log[-1]["active"],
                round(log[-1]["kl"], 5),
                round(time.monotonic() - t0),
            )
    metrics = audit(seed, core, model.eval(), initial)
    run = dict(seed=seed, ticks=STEPS * N * LENGTH, reward=REWARD, log=log, audit=metrics)
    path = OUT / f"rank-{seed}.pt"
    path.with_suffix(".json").write_text(json.dumps(run, allow_nan=False, indent=1))
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state=model.cpu().state_dict(), seed=seed), tmp)
    tmp.replace(path)
    print("saved", seed, sum(d["active"] for d in log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS[args.worker :: args.workers]:
        if not (OUT / f"rank-{seed}.pt").exists():
            train(seed)
