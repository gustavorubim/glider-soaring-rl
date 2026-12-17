"""Train a lift predictor and blind control. Only this module generates hidden labels."""

import argparse
import json
import math

import numpy as np
import torch
import world_sense as W
from numba import njit, prange
from torch.nn import functional as F
from world_sense_study import MIX
from world_thermal import parent, settings
from world_visual import OUT, SEEDS
from world_visual_predict import BASE, DISTANCES, TRACKS, WIDTH, eligible, features, network
from world_visual_sensor import Camera

from soaring_rl.world import air, fleet
from soaring_rl.world import flight as f


@njit(parallel=True, cache=True)
def labels(ids, st, pr, sky, weather, vol, meta, course, x):
    """Counterfactual sample at each ETA, using local drift and a nominal glide sink."""
    y = np.zeros(x.shape[:3], np.float32)
    for row in prange(len(ids)):
        i = ids[row]
        s = st[i]
        east, north = course[i]
        u, v = f.drift(s)
        future = s.copy()
        for j in range(len(TRACKS)):
            a = TRACKS[j]
            dx = east * math.cos(a) + north * math.sin(a)
            dy = north * math.cos(a) - east * math.sin(a)
            for k in range(len(DISTANCES)):
                seconds = x[row, j, k, 1] * 150
                future[f.S_X] = s[f.S_GX] + dx * DISTANCES[k]
                future[f.S_Y] = s[f.S_GY] + dy * DISTANCES[k]
                future[f.S_T] = s[f.S_T] + seconds
                f.refresh(future, pr[i], sky[i], weather)
                y[row, j, k] = air.vertical(
                    sky[i],
                    vol,
                    meta,
                    future[f.S_X],
                    future[f.S_Y],
                    max(200, s[f.S_H] - seconds * 0.85 - future[f.S_GND]),
                    future[f.S_T],
                    s[f.S_DX] + seconds * u,
                    s[f.S_DY] + seconds * v,
                    future[f.S_WST],
                    future[f.S_TOP],
                )
    return y


def examples(seed):
    rng = np.random.default_rng(seed + 350)
    actor = W.Flyer(W.load(parent(seed))[0])
    flt = W.Air(
        1024,
        seed=8_000_000_000 + seed * 10_000_000,
        split="train",
        shift=MIX,
        reward=dict(fleet.REWARD),
        **settings(),
    )
    camera = Camera(flt.n)
    rows = []
    for step in range(384):
        obs = flt.observe()
        clouds = camera.read(flt, obs)
        kind, act = actor(obs, flt)
        if step % 3 == 1:
            ids = eligible(kind, act, obs, clouds)
            if len(ids):
                ids = rng.choice(ids, min(128, len(ids)), replace=False)
                x = features(ids, obs, flt.st, clouds)
                y = labels(
                    ids, flt.st, flt.pr, flt.sky, flt.book.W, flt.vol, flt.meta, flt.course(), x
                )
                days = flt.pr[ids, f.P_DAY].astype(int)
                rows.append((x, y, days))
        _, ended = flt.step(kind, act)
        camera.reset(ended)
        flt.finish()
    x, y, days = [np.concatenate(z) for z in zip(*rows, strict=True)]
    # All samples from the same training date stay together. No validation or test weather here.
    hold = flt.book.day[days].astype(int) % 5 == 0
    if not (hold.any() and (~hold).any() and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Invalid training split or labels")
    print(seed, "training snapshots", len(x), "held out", hold.sum())
    return x, y, hold


def fit(seed, x, y, hold, blind):
    torch.manual_seed(1920 + seed)
    model = network().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    train = torch.as_tensor(x[~hold], device="cuda").reshape(-1, WIDTH)
    target = torch.as_tensor(y[~hold], device="cuda").flatten()
    test = torch.as_tensor(x[hold], device="cuda")
    truth = torch.as_tensor(y[hold], device="cuda")
    if blind:
        train[..., BASE:] = 0
        test[..., BASE:] = 0
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]["lr"] = 0.0006
        for idx in torch.randperm(len(train), device="cuda").split(8192):
            z = model(train[idx])
            v = target[idx]
            bce = F.binary_cross_entropy_with_logits(z[:, 1], (v > 1).float())
            loss = F.mse_loss(z[:, 0], v) + bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = model(test)
        p = pred[..., 1].sigmoid()
        event = (truth > 1).float()
        best = pred[..., 0].mean(2).argmax(1)
        stats = dict(
            snapshots=len(x),
            held=int(hold.sum()),
            points=truth.numel(),
            rmse=(pred[..., 0] - truth).square().mean().sqrt().item(),
            brier=(p - event).square().mean().item(),
            event=event.mean().item(),
            predicted=p.mean().item(),
            best_track=truth.mean(2).gather(1, best[:, None]).mean().item(),
            all_tracks=truth.mean().item(),
        )
    print(seed, "blind" if blind else "camera", stats)
    return model.cpu(), stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in SEEDS[args.worker :: args.workers]:
        path = OUT / f"predict-{seed}.pt"
        if path.exists():
            continue
        data = examples(seed)
        model, visual = fit(seed, *data, blind=False)
        _, blind = fit(seed, *data, blind=True)
        path.with_suffix(".json").write_text(json.dumps(dict(camera=visual, blind=blind), indent=1))
        tmp = path.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(), seed=seed), tmp)
        tmp.replace(path)
